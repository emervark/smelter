use std::sync::Arc;

use ash::vk;
use images::DecodingImages;
pub(crate) use parameters::SessionParams;
use parameters::VideoSessionParametersManager;

use crate::backends::vulkan::{
    codec::DecodeCodec,
    vulkan_decoder::{DecoderTracker, DecoderTrackerWaitState, ImageModifiers, VulkanDecoderError},
    vulkan_device::{DecodingDevice, queues::SubmitSync},
    wrappers::{
        DecodeInputBufferPool, OpenCommandBuffer, ProfileInfo, QueryPool, ResultQueryPool,
        VideoSession,
    },
};

mod images;
mod parameters;

pub(super) struct VideoSessionResources<'a, C: DecodeCodec> {
    pub(crate) video_session: Arc<VideoSession>,
    pub(crate) parameters: SessionParams<'a, C>,
    pub(crate) parameters_manager: VideoSessionParametersManager<C>,
    pub(crate) decoding_images: DecodingImages<'a>,
    pub(crate) decode_query_pool: Option<ResultQueryPool<vk::QueryResultStatusKHR>>,
    pub(crate) decode_buffer_pool: DecodeInputBufferPool<'a>,
    pub(crate) initialized: bool,
    parameters_scheduled_for_reset: Option<SessionParams<'a, C>>,
    image_modifiers: ImageModifiers,
}

impl<'a, C: DecodeCodec> VideoSessionResources<'a, C> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        decoding_device: &DecodingDevice<C>,
        decode_buffer: OpenCommandBuffer,
        params: SessionParams<'a, C>,
        initial_store: C::ParameterSetStore,
        tracker: &mut DecoderTracker,
        image_modifiers: ImageModifiers,
        decode_query_pool_size: u32,
    ) -> Result<Self, VulkanDecoderError> {
        Self::validate_session_params(decoding_device, &params)?;

        let video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.decode_queues,
            &params.profile_info.profile_info,
            params.max_coded_extent,
            params.max_dpb_slots,
            params.max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &decoding_device
                .profile_capabilities
                .video_capabilities
                .std_header_version,
        )?);

        let parameters_manager = VideoSessionParametersManager::new_with_store(
            decoding_device,
            video_session.session,
            initial_store,
        )?;

        let decoding_images = Self::new_decoding_images(
            decoding_device,
            &params.profile_info,
            params.max_coded_extent,
            params.max_dpb_slots,
            decode_buffer,
            tracker,
            image_modifiers,
        )?;

        let decode_query_pool = if decoding_device
            .decode_queues
            .supports_result_status_queries()
        {
            Some(Self::new_query_pool(
                decoding_device,
                params.profile_info.profile_info,
                decode_query_pool_size,
            )?)
        } else {
            None
        };

        let decode_buffer_pool = DecodeInputBufferPool::new(
            decoding_device.allocator.clone(),
            params.profile_info.clone(),
        );

        Ok(VideoSessionResources {
            parameters: params,
            video_session,
            parameters_manager,
            decoding_images,
            decode_query_pool,
            decode_buffer_pool,
            initialized: false,
            parameters_scheduled_for_reset: None,
            image_modifiers,
        })
    }

    fn validate_session_params(
        decoding_device: &DecodingDevice<C>,
        params: &SessionParams<'_, C>,
    ) -> Result<(), VulkanDecoderError> {
        let max_level_idc = C::max_level_idc(
            &decoding_device
                .profile_capabilities
                .codec_decode_capabilities,
        )?;
        if params.level_idc > max_level_idc {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream has level_idc = {}, while the GPU can decode at most {}",
                params.level_idc, max_level_idc
            )));
        }

        let video_caps = &decoding_device.profile_capabilities.video_capabilities;
        if params.max_dpb_slots > video_caps.max_dpb_slots {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream requires {} DPB slots, while the GPU supports at most {}",
                params.max_dpb_slots, video_caps.max_dpb_slots
            )));
        }
        if params.max_active_references > video_caps.max_active_reference_pictures {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream requires {} active references, while the GPU supports at most {}",
                params.max_active_references, video_caps.max_active_reference_pictures
            )));
        }

        Ok(())
    }

    pub(crate) fn process_parameter_set(
        &mut self,
        param: C::ParameterSet,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<(), VulkanDecoderError> {
        if let Some(new_session_params) = C::session_params_from_parameter_set(&param, usage_info)?
        {
            let current_session_params = self
                .parameters_scheduled_for_reset
                .take()
                .unwrap_or_else(|| self.parameters.clone());

            self.parameters_scheduled_for_reset = Some(SessionParams::combine(
                current_session_params,
                new_session_params,
            ));
        }

        self.parameters_manager.put_parameter_set(param)?;

        Ok(())
    }

    pub(crate) fn ensure_session(
        &mut self,
        decoding_device: &DecodingDevice<C>,
        decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
        picture_coded_extent: vk::Extent2D,
    ) -> Result<(), VulkanDecoderError> {
        if let Some(new_params) = self.parameters_scheduled_for_reset.take() {
            if self.parameters.is_valid(&new_params) {
                // no need to change the session
                self.parameters.max_num_reorder_frames = new_params.max_num_reorder_frames;
            } else {
                self.recreate_session(new_params, decoding_device, decode_buffer, tracker)?;
            }
        }

        // The active SPS can have coded_extent smaller than max_coded_extent
        self.decoding_images
            .update_coded_extent(picture_coded_extent)?;

        Ok(())
    }

    fn recreate_session(
        &mut self,
        params: SessionParams<'a, C>,
        decoding_device: &DecodingDevice<C>,
        decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
    ) -> Result<(), VulkanDecoderError> {
        Self::validate_session_params(decoding_device, &params)?;

        if self.parameters.profile_key != params.profile_key {
            self.decode_query_pool = match self.decode_query_pool.as_ref() {
                Some(pool) => Some(Self::new_query_pool(
                    decoding_device,
                    params.profile_info.profile_info,
                    pool.query_count(),
                )?),
                None => None,
            };
            self.decode_buffer_pool = DecodeInputBufferPool::new(
                decoding_device.allocator.clone(),
                params.profile_info.clone(),
            );
        }

        self.video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.decode_queues,
            &params.profile_info.profile_info,
            params.max_coded_extent,
            params.max_dpb_slots,
            params.max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &decoding_device
                .profile_capabilities
                .video_capabilities
                .std_header_version,
        )?);

        self.parameters_manager
            .change_session(self.video_session.session)?;

        self.decoding_images = Self::new_decoding_images(
            decoding_device,
            &params.profile_info,
            self.video_session.max_coded_extent,
            self.video_session.max_dpb_slots,
            decode_buffer,
            tracker,
            self.image_modifiers,
        )?;

        self.parameters = params;
        self.initialized = false;

        Ok(())
    }

    /// Creates a new buffer of reference images used for decoding.
    ///
    /// If you're replacing existing decoding images, make sure the old references won't be used,
    /// e.g. do it right before decoding an IDR / IRAP with `NoRaslOutputFlag == 1`.
    fn new_decoding_images(
        decoding_device: &DecodingDevice<C>,
        profile: &ProfileInfo,
        max_coded_extent: vk::Extent2D,
        max_dpb_slots: u32,
        mut decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
        image_modifiers: ImageModifiers,
    ) -> Result<DecodingImages<'a>, VulkanDecoderError> {
        let mut dpb_format = decoding_device.profile_capabilities.dpb_format_properties;
        // image modifiers are only applied to the output picture, which is the dst_image if it
        // exists, dpb otherwise
        if decoding_device
            .profile_capabilities
            .dst_format_properties
            .is_none()
        {
            dpb_format.image_create_flags |= image_modifiers.create_flags;
            dpb_format.image_usage_flags |= image_modifiers.usage_flags;
        }
        let dst_format = decoding_device
            .profile_capabilities
            .dst_format_properties
            .map(|p| {
                p.image_create_flags(p.image_create_flags | image_modifiers.create_flags)
                    .image_usage_flags(p.image_usage_flags | image_modifiers.usage_flags)
            });

        let decoding_images = DecodingImages::new(
            decoding_device,
            &mut decode_buffer,
            tracker.image_layout_tracker.clone(),
            profile,
            &dpb_format,
            &dst_format,
            max_coded_extent,
            max_dpb_slots,
            image_modifiers.additional_queue_index as u32,
        )?;

        decoding_device.decode_queues.submit(
            decode_buffer.end()?,
            &mut tracker.semaphore_tracker,
            SubmitSync::WaitOnPrevious {
                wait_stages: vk::PipelineStageFlags2::ALL_COMMANDS,
                additional_wait: None,
            },
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::NewDecodingImagesLayoutTransition,
        )?;

        Ok(decoding_images)
    }

    fn new_query_pool(
        device: &DecodingDevice<C>,
        profile: vk::VideoProfileInfoKHR,
        query_count: u32,
    ) -> Result<ResultQueryPool<vk::QueryResultStatusKHR>, VulkanDecoderError> {
        let pool = QueryPool::new(
            device.device.clone(),
            vk::QueryType::RESULT_STATUS_ONLY_KHR,
            query_count,
            Some(profile),
            None::<vk::VideoProfileInfoKHR>,
        )?;

        Ok(ResultQueryPool::new(pool, query_count))
    }

    pub(crate) fn free_reference_picture(&mut self, i: usize) {
        self.decoding_images.free_reference_picture(i);
    }
}
