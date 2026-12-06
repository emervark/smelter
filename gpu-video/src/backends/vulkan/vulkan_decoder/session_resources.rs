use std::sync::Arc;

use ash::vk;
use images::DecodingImages;
pub(crate) use parameters::SessionParams;
use parameters::VideoSessionParametersManager;

use crate::backends::vulkan::{
    codec::DecodeCodec,
    vulkan_decoder::{DecoderTracker, DecoderTrackerWaitState, ImageModifiers, VulkanDecoderError},
    vulkan_device::{DecodingDevice, caps::NativeDecodeProfileCapabilities, queues::SubmitSync},
    wrappers::{
        DecodeInputBufferPool, OpenCommandBuffer, ProfileInfo, QueryPool, ResultQueryPool,
        VideoSession,
    },
};

mod images;
mod parameters;

pub(super) struct VideoSessionResources<'a, C: DecodeCodec> {
    pub(crate) parameters: SessionParams<'a, C>,
    pub(crate) profile_capabilities: NativeDecodeProfileCapabilities<C>,
    // `parameters_manager` must be dropped before `video_session` because
    // `VkVideoSessionParametersKHR` is a child of `VkVideoSessionKHR`.
    pub(crate) parameters_manager: VideoSessionParametersManager<C>,
    pub(crate) video_session: Arc<VideoSession>,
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
        let profile_capabilities = Self::validate_session_params(decoding_device, &params)?;
        let reference_picture_format = profile_capabilities.dpb_format_properties.format;
        let picture_format = profile_capabilities
            .dst_format_properties
            .map_or(reference_picture_format, |dst| dst.format);

        let video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.decode_queues,
            &params.profile_info.profile_info,
            picture_format,
            reference_picture_format,
            params.max_coded_extent,
            params.max_dpb_slots,
            params.max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &profile_capabilities.video_capabilities.std_header_version,
        )?);

        let parameters_manager = VideoSessionParametersManager::new_with_store(
            video_session.clone(),
            initial_store,
            &params.profile_key,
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

        let decoding_images = Self::new_decoding_images(
            decoding_device,
            &profile_capabilities,
            &params.profile_info,
            params.max_coded_extent,
            params.max_dpb_slots,
            decode_buffer,
            tracker,
            image_modifiers,
        )?;

        Ok(VideoSessionResources {
            parameters: params,
            profile_capabilities,
            parameters_manager,
            video_session,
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
    ) -> Result<NativeDecodeProfileCapabilities<C>, VulkanDecoderError> {
        let profile_caps = decoding_device.profile_capabilities(&params.profile_key)?;
        Self::validate_against_capabilities(profile_caps, params)?;
        Ok(profile_caps.clone())
    }

    fn validate_against_capabilities(
        profile_caps: &NativeDecodeProfileCapabilities<C>,
        params: &SessionParams<'_, C>,
    ) -> Result<(), VulkanDecoderError> {
        let max_level_idc = C::max_level_idc(&profile_caps.codec_decode_capabilities)?;
        if params.level_idc > max_level_idc {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream has level_idc = {}, while the GPU can decode at most {}",
                params.level_idc, max_level_idc
            )));
        }

        let video_caps = &profile_caps.video_capabilities;
        let min_extent = video_caps.min_coded_extent;
        let max_extent = video_caps.max_coded_extent;
        if params.max_coded_extent.width == 0
            || params.max_coded_extent.height == 0
            || params.max_coded_extent.width < min_extent.width
            || params.max_coded_extent.height < min_extent.height
            || params.max_coded_extent.width > max_extent.width
            || params.max_coded_extent.height > max_extent.height
        {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream coded extent {}x{} is outside GPU supported range {}x{}..={}x{}",
                params.max_coded_extent.width,
                params.max_coded_extent.height,
                min_extent.width,
                min_extent.height,
                max_extent.width,
                max_extent.height,
            )));
        }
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
        decoding_device: &DecodingDevice<C>,
        param: C::ParameterSet,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<(), VulkanDecoderError> {
        let maybe_new_params = C::session_params_from_parameter_set(&param, usage_info)?;
        if let Some(new_session_params) = &maybe_new_params {
            // Ensure the requested profile is supported by this device/output path before
            // mutating session parameter state.
            decoding_device.profile_capabilities(&new_session_params.profile_key)?;
        }

        if let Some(new_session_params) = maybe_new_params {
            let current_session_params = self
                .parameters_scheduled_for_reset
                .take()
                .unwrap_or_else(|| self.parameters.clone());

            self.parameters_scheduled_for_reset = Some(SessionParams::combine(
                current_session_params,
                new_session_params,
            ));
        }

        let defer_vk_update =
            self.parameters_scheduled_for_reset
                .as_ref()
                .is_some_and(|scheduled| {
                    !C::is_profile_compatible(&self.parameters.profile_key, &scheduled.profile_key)
                });

        if defer_vk_update {
            self.parameters_manager
                .store_parameter_set_deferred(param)?;
        } else {
            self.parameters_manager.put_parameter_set(param)?;
        }

        Ok(())
    }

    pub(crate) fn ensure_session(
        &mut self,
        decoding_device: &DecodingDevice<C>,
        decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
        picture_coded_extent: vk::Extent2D,
        active_params: SessionParams<'a, C>,
    ) -> Result<(), VulkanDecoderError> {
        let target_params = match self.parameters_scheduled_for_reset.take() {
            Some(scheduled)
                if C::can_share_session(&scheduled.profile_key, &active_params.profile_key) =>
            {
                SessionParams::combine(scheduled, active_params)
            }
            _ if C::can_share_session(&self.parameters.profile_key, &active_params.profile_key) => {
                SessionParams::combine(self.parameters.clone(), active_params)
            }
            _ => active_params,
        };

        if self.parameters.is_valid(&target_params) {
            // No need to recreate the session; sync any deferred parameter sets if needed.
            self.parameters.max_num_reorder_frames = target_params.max_num_reorder_frames;
            self.parameters_manager
                .flush_deferred(&self.parameters.profile_key)?;
        } else {
            self.recreate_session(target_params, decoding_device, decode_buffer, tracker)?;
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
        let profile_capabilities = Self::validate_session_params(decoding_device, &params)?;

        let new_profile_pools = if self.parameters.profile_key != params.profile_key {
            let query_pool = match self.decode_query_pool.as_ref() {
                Some(pool) => Some(Self::new_query_pool(
                    decoding_device,
                    params.profile_info.profile_info,
                    pool.query_count(),
                )?),
                None => None,
            };
            let buffer_pool = DecodeInputBufferPool::new(
                decoding_device.allocator.clone(),
                params.profile_info.clone(),
            );
            Some((query_pool, buffer_pool))
        } else {
            None
        };

        let reference_picture_format = profile_capabilities.dpb_format_properties.format;
        let picture_format = profile_capabilities
            .dst_format_properties
            .map_or(reference_picture_format, |dst| dst.format);

        let new_video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.decode_queues,
            &params.profile_info.profile_info,
            picture_format,
            reference_picture_format,
            params.max_coded_extent,
            params.max_dpb_slots,
            params.max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &profile_capabilities.video_capabilities.std_header_version,
        )?);

        let new_parameters = self
            .parameters_manager
            .prepare_session_parameters(new_video_session.clone(), &params.profile_key)?;

        // Submit image layout transitions as the last fallible operation so no error after
        // submission can drop in-flight images.
        let new_decoding_images = Self::new_decoding_images(
            decoding_device,
            &profile_capabilities,
            &params.profile_info,
            new_video_session.max_coded_extent,
            new_video_session.max_dpb_slots,
            decode_buffer,
            tracker,
            self.image_modifiers,
        )?;

        // Commit session parameters before replacing `self.video_session` so the old
        // `VkVideoSessionParametersKHR` is dropped before its parent `VkVideoSessionKHR`.
        self.parameters_manager
            .commit_session(new_video_session.clone(), new_parameters);
        self.video_session = new_video_session;
        self.decoding_images = new_decoding_images;
        if let Some((query_pool, buffer_pool)) = new_profile_pools {
            self.decode_query_pool = query_pool;
            self.decode_buffer_pool = buffer_pool;
        }
        self.profile_capabilities = profile_capabilities;
        self.parameters = params;
        self.initialized = false;

        Ok(())
    }

    /// Creates a new buffer of reference images used for decoding.
    ///
    /// If you're replacing existing decoding images, make sure the old references won't be used,
    /// e.g. do it right before decoding an IDR / IRAP with `NoRaslOutputFlag == 1`.
    #[allow(clippy::too_many_arguments)]
    fn new_decoding_images(
        decoding_device: &DecodingDevice<C>,
        profile_capabilities: &NativeDecodeProfileCapabilities<C>,
        profile: &ProfileInfo,
        max_coded_extent: vk::Extent2D,
        max_dpb_slots: u32,
        mut decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
        image_modifiers: ImageModifiers,
    ) -> Result<DecodingImages<'a>, VulkanDecoderError> {
        let mut dpb_format = profile_capabilities.dpb_format_properties;
        // image modifiers are only applied to the output picture, which is the dst_image if it
        // exists, dpb otherwise
        if profile_capabilities.dst_format_properties.is_none() {
            dpb_format.image_create_flags |= image_modifiers.create_flags;
            dpb_format.image_usage_flags |= image_modifiers.usage_flags;
        }
        let dst_format = profile_capabilities.dst_format_properties.map(|p| {
            p.image_create_flags(p.image_create_flags | image_modifiers.create_flags)
                .image_usage_flags(p.image_usage_flags | image_modifiers.usage_flags)
        });

        let decoding_images = DecodingImages::new(
            decoding_device,
            &mut decode_buffer,
            tracker.image_layout_tracker.clone(),
            profile,
            &profile_capabilities.video_capabilities,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::vulkan::codec::h265::{H265Codec, decode::H265DecodeProfileKey};

    #[test]
    fn align_image_extent_keeps_granularity_alignment() {
        let aligned = images::align_image_extent(
            vk::Extent2D {
                width: 1920,
                height: 1080,
            },
            vk::Extent2D {
                width: 64,
                height: 64,
            },
        )
        .unwrap();
        assert_eq!(
            aligned,
            vk::Extent2D {
                width: 1920,
                height: 1088,
            }
        );
        assert_eq!(aligned.width % 64, 0);
        assert_eq!(aligned.height % 64, 0);

        // Zero granularity falls back to 1 instead of panicking.
        let unaligned = images::align_image_extent(
            vk::Extent2D {
                width: 352,
                height: 288,
            },
            vk::Extent2D {
                width: 0,
                height: 0,
            },
        )
        .unwrap();
        assert_eq!(
            unaligned,
            vk::Extent2D {
                width: 352,
                height: 288,
            }
        );
    }

    #[test]
    fn validate_session_params_checks_coded_extent_bounds() {
        let caps = NativeDecodeProfileCapabilities::<H265Codec> {
            video_capabilities: vk::VideoCapabilitiesKHR::default()
                .min_coded_extent(vk::Extent2D {
                    width: 64,
                    height: 64,
                })
                .max_coded_extent(vk::Extent2D {
                    width: 1920,
                    height: 1080,
                })
                .max_dpb_slots(16)
                .max_active_reference_pictures(15),
            decode_capabilities: vk::VideoDecodeCapabilitiesKHR::default(),
            codec_decode_capabilities: vk::VideoDecodeH265CapabilitiesKHR::default()
                .max_level_idc(vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1),
            dpb_format_properties: vk::VideoFormatPropertiesKHR::default(),
            dst_format_properties: None,
        };

        let make_params = |width: u32, height: u32| SessionParams::<H265Codec> {
            max_coded_extent: vk::Extent2D { width, height },
            max_dpb_slots: 5,
            max_active_references: 4,
            max_num_reorder_frames: 2,
            profile_info: Arc::new(ProfileInfo::new(
                vk::VideoProfileInfoKHR::default(),
                Vec::new(),
            )),
            profile_key: H265DecodeProfileKey {
                profile_idc: vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
            },
            level_idc: 120,
        };

        assert!(
            VideoSessionResources::<H265Codec>::validate_against_capabilities(
                &caps,
                &make_params(1920, 1080),
            )
            .is_ok()
        );
        assert!(matches!(
            VideoSessionResources::<H265Codec>::validate_against_capabilities(
                &caps,
                &make_params(1922, 1080),
            ),
            Err(VulkanDecoderError::InvalidInputData(_))
        ));
        assert!(matches!(
            VideoSessionResources::<H265Codec>::validate_against_capabilities(
                &caps,
                &make_params(1920, 1088),
            ),
            Err(VulkanDecoderError::InvalidInputData(_))
        ));
        assert!(matches!(
            VideoSessionResources::<H265Codec>::validate_against_capabilities(
                &caps,
                &make_params(32, 64),
            ),
            Err(VulkanDecoderError::InvalidInputData(_))
        ));
    }
}
