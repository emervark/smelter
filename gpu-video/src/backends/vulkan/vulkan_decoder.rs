use ash::vk;
use tracing::error;

use std::sync::Arc;

use rustc_hash::FxHashMap;
pub(crate) use session_resources::SessionParams;
use session_resources::VideoSessionResources;

use crate::{
    ParserErrorH264, ParserErrorH265, PixelFormat, RawFrameData, ReferenceManagementError,
    VideoBackendError,
    backends::vulkan::{
        VulkanCommonError,
        codec::{
            DecodeCodec,
            h264::{H264Codec, decode::H264ParameterSet},
            h265::{H265Codec, decode::H265ParameterSet},
        },
        vulkan_device::{DecodingDevice, queues::SubmitSync},
        wrappers::*,
    },
    decoders::VideoDecoderError,
    frame_sorter::{DecodeResult, DecodeResultMetadata},
    parameters::DecoderUsage,
    parser::{
        decoder_instructions::DecoderInstruction, h265::reference_manager::DecoderInstructionH265,
        reference_manager::ReferenceId,
    },
};

pub mod decoders_h264;
pub mod decoders_h265;
mod session_resources;

pub(crate) enum VulkanDecodeInstruction<C: DecodeCodec> {
    Decode {
        decode_info: C::DecodeInfo,
        reference_id: ReferenceId,
        reset_session: bool,
    },
    Drop {
        reference_ids: Vec<ReferenceId>,
    },
    ParameterSet(C::ParameterSet),
}

impl From<DecoderInstruction> for VulkanDecodeInstruction<H264Codec> {
    fn from(instruction: DecoderInstruction) -> Self {
        match instruction {
            DecoderInstruction::Decode {
                decode_info,
                reference_id,
            } => Self::Decode {
                decode_info,
                reference_id,
                reset_session: false,
            },
            DecoderInstruction::Idr {
                decode_info,
                reference_id,
            } => Self::Decode {
                decode_info,
                reference_id,
                reset_session: true,
            },
            DecoderInstruction::Drop { reference_ids } => Self::Drop { reference_ids },
            DecoderInstruction::Sps { sps, .. } => Self::ParameterSet(H264ParameterSet::Sps(sps)),
            DecoderInstruction::Pps { pps, .. } => Self::ParameterSet(H264ParameterSet::Pps(pps)),
        }
    }
}

impl From<DecoderInstructionH265> for VulkanDecodeInstruction<H265Codec> {
    fn from(instruction: DecoderInstructionH265) -> Self {
        match instruction {
            DecoderInstructionH265::Vps(vps) => Self::ParameterSet(H265ParameterSet::Vps(vps)),
            DecoderInstructionH265::Sps(sps) => Self::ParameterSet(H265ParameterSet::Sps(sps)),
            DecoderInstructionH265::Pps(pps) => Self::ParameterSet(H265ParameterSet::Pps(pps)),
            DecoderInstructionH265::Drop { reference_ids } => Self::Drop { reference_ids },
            DecoderInstructionH265::Decode {
                decode_info,
                reference_id,
                reset_session,
            } => Self::Decode {
                decode_info,
                reference_id,
                reset_session,
            },
        }
    }
}

pub(crate) struct VulkanDecoder<'a, C: DecodeCodec> {
    video_session_resources: Option<VideoSessionResources<'a, C>>,
    pre_session_parameters: C::ParameterSetStore,
    pub(crate) tracker: DecoderTracker,
    reference_id_to_dpb_slot_index: FxHashMap<ReferenceId, usize>,
    last_non_reference_id: Option<ReferenceId>,
    decoding_device: Arc<DecodingDevice<C>>,
    usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    image_modifiers: ImageModifiers,
    decode_query_pool_size: u32,
    #[cfg(feature = "wgpu")]
    wgpu_wait_semaphore: Option<Arc<WgpuQueueWaitSemaphore>>,
    /// [`crate::parameters::WgpuOutputWait::Cpu`]: block until a frame's copy has
    /// finished instead of making the wgpu queue wait for it.
    #[cfg(feature = "wgpu")]
    pub(crate) cpu_output_wait: bool,
}

impl<C: DecodeCodec> Drop for VulkanDecoder<'_, C> {
    fn drop(&mut self) {
        if let Err(err) = self.tracker.semaphore_tracker.wait(u64::MAX) {
            error!("Failed to wait for decoder submission: {err}");
        }
    }
}

impl<C: DecodeCodec> VulkanDecoder<'_, C> {
    pub(crate) fn new(
        decoding_device: Arc<DecodingDevice<C>>,
        usage_flags: crate::parameters::DecoderUsage,
        image_modifiers: ImageModifiers,
        decode_query_pool_size: u32,
    ) -> Result<Self, VulkanDecoderError> {
        let command_buffer_pools = DecoderCommandBufferPools {
            transfer: CommandBufferPool::new(
                decoding_device.vulkan_device.clone(),
                decoding_device.vulkan_device.queues.transfer.family_index,
            )?,
            decode: CommandBufferPool::new(
                decoding_device.vulkan_device.clone(),
                decoding_device.decode_queues.family_index,
            )?,
        };

        let tracker = Tracker::new(
            decoding_device.vulkan_device.device.clone(),
            command_buffer_pools,
            Some("decoder"),
        )?;

        let usage_info =
            vk::VideoDecodeUsageInfoKHR::default().video_usage_hints(usage_flags.into());

        Ok(Self {
            decoding_device,
            video_session_resources: None,
            pre_session_parameters: C::ParameterSetStore::default(),
            tracker,
            reference_id_to_dpb_slot_index: Default::default(),
            last_non_reference_id: None,
            usage_info,
            image_modifiers,
            decode_query_pool_size,
            #[cfg(feature = "wgpu")]
            wgpu_wait_semaphore: None,
            #[cfg(feature = "wgpu")]
            cpu_output_wait: false,
        })
    }
}

impl<'a, C: DecodeCodec> VulkanDecoder<'a, C> {
    pub(crate) fn decode<'b>(
        &'b mut self,
        instruction: VulkanDecodeInstruction<C>,
    ) -> Result<Option<DecodeSubmission<'b, 'a, C>>, VulkanDecoderError> {
        match instruction {
            VulkanDecodeInstruction::Decode {
                decode_info,
                reference_id,
                reset_session,
            } => {
                return self
                    .do_decode(&decode_info, reference_id, reset_session)
                    .map(Option::Some);
            }

            VulkanDecodeInstruction::Drop { reference_ids } => {
                for reference_id in reference_ids {
                    match self.reference_id_to_dpb_slot_index.remove(&reference_id) {
                        Some(dpb_idx) => {
                            if let Some(session) = self.video_session_resources.as_mut() {
                                session.free_reference_picture(dpb_idx);
                            }
                        }
                        None if self.last_non_reference_id == Some(reference_id) => {
                            self.last_non_reference_id = None;
                        }
                        None => return Err(VulkanDecoderError::NonExistentReferenceRequested),
                    };
                }
            }

            VulkanDecodeInstruction::ParameterSet(param) => self.process_parameter_set(param)?,
        }

        Ok(None)
    }

    fn process_parameter_set(&mut self, param: C::ParameterSet) -> Result<(), VulkanDecoderError> {
        match self.video_session_resources.as_mut() {
            Some(session) => {
                session.process_parameter_set(&self.decoding_device, param, self.usage_info)?
            }
            None => {
                if C::requires_existing_session(&param) {
                    return Err(VulkanDecoderError::NoSession);
                }

                let maybe_session_params =
                    C::session_params_from_parameter_set(&param, self.usage_info)?;
                if let Some(session_params) = &maybe_session_params {
                    self.decoding_device
                        .profile_capabilities(&session_params.profile_key)?;
                }
                C::insert_parameter_set(&mut self.pre_session_parameters, param)?;

                if let Some(session_params) = maybe_session_params {
                    let initial_store = std::mem::take(&mut self.pre_session_parameters);
                    self.video_session_resources = Some(VideoSessionResources::new(
                        &self.decoding_device,
                        self.tracker.command_buffer_pools.decode.begin_buffer()?,
                        session_params,
                        initial_store,
                        &mut self.tracker,
                        self.image_modifiers,
                        self.decode_query_pool_size,
                    )?);
                }
            }
        }

        Ok(())
    }

    fn do_decode<'b>(
        &'b mut self,
        decode_information: &C::DecodeInfo,
        reference_id: ReferenceId,
        reset_session: bool,
    ) -> Result<DecodeSubmission<'b, 'a, C>, VulkanDecoderError> {
        let video_session_resources = self
            .video_session_resources
            .as_mut()
            .ok_or(VulkanDecoderError::NoSession)?;

        let picture_meta = C::active_picture_meta(
            video_session_resources.parameters_manager.store(),
            decode_information,
        )?;
        let active_params = C::session_params_for_picture(
            video_session_resources.parameters_manager.store(),
            decode_information,
            self.usage_info,
        )?;

        if reset_session {
            video_session_resources.ensure_session(
                &self.decoding_device,
                self.tracker.command_buffer_pools.decode.begin_buffer()?,
                &mut self.tracker,
                picture_meta.coded_extent,
                active_params,
            )?;
        } else if !C::is_profile_compatible(
            &video_session_resources.parameters.profile_key,
            &active_params.profile_key,
        ) {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream switched profile from {:?} to {:?} without an IRAP session reset",
                video_session_resources.parameters.profile_key, active_params.profile_key
            )));
        }

        // upload bitstream data to a buffer
        let bitstream = C::bitstream_bytes(decode_information);
        let alignment = video_session_resources
            .profile_capabilities
            .video_capabilities
            .min_bitstream_buffer_size_alignment
            .max(1);
        let size = (bitstream.len() as u64).max(1).next_multiple_of(alignment);

        let mut buffer = video_session_resources.decode_buffer_pool.buffer()?;
        buffer.upload_data(
            bitstream,
            size,
            &video_session_resources.parameters.profile_info,
        )?;

        // Session reset (H.264 IDR, H.265 IRAP with NoRaslOutputFlag=1) drops all prior DPB slots.
        if reset_session {
            video_session_resources
                .decoding_images
                .reset_all_allocations();

            self.reference_id_to_dpb_slot_index.clear();
            self.last_non_reference_id = None;
            video_session_resources.initialized = false;
        }

        // begin video coding
        let mut cmd_buffer = self.tracker.command_buffer_pools.decode.begin_buffer()?;

        video_session_resources
            .decoding_images
            .dpb
            .image
            .image_with_view
            .transition_layout(
                &mut cmd_buffer,
                vk::PipelineStageFlags2::VIDEO_DECODE_KHR
                    ..vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                    ..vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_READ_KHR,
                vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
                vk::ImageSubresourceRange {
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                },
            )?;

        if let Some(dst) = &video_session_resources.decoding_images.dst_image {
            dst.image_with_view.transition_layout(
                &mut cmd_buffer,
                vk::PipelineStageFlags2::VIDEO_DECODE_KHR
                    ..vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                    ..vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_READ_KHR,
                vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                vk::ImageSubresourceRange {
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                },
            )?;
        }

        let memory_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
            .src_access_mask(vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
            .dst_access_mask(
                vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
            );

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .cmd_pipeline_barrier2(
                    cmd_buffer.buffer(),
                    &vk::DependencyInfo::default().memory_barriers(&[memory_barrier]),
                )
        };

        let result_query = video_session_resources
            .decode_query_pool
            .as_mut()
            .map(|p| p.query());

        if let Some(query) = result_query.as_ref() {
            query.reset(cmd_buffer.buffer());
        }

        let begin_reference_slots = video_session_resources
            .decoding_images
            .reference_slot_info();

        let begin_info = vk::VideoBeginCodingInfoKHR::default()
            .video_session(video_session_resources.video_session.session)
            .video_session_parameters(video_session_resources.parameters_manager.parameters())
            .reference_slots(&begin_reference_slots);

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .video_queue_ext
                .cmd_begin_video_coding_khr(cmd_buffer.buffer(), &begin_info)
        };

        // Reset the video session on IDR / IRAP(NoRaslOutputFlag=1) or first decode on a fresh session.
        // `initialized` is committed only after `decode_queues.submit` succeeds.
        if !video_session_resources.initialized {
            let control_info = vk::VideoCodingControlInfoKHR::default()
                .flags(vk::VideoCodingControlFlagsKHR::RESET);

            unsafe {
                self.decoding_device
                    .vulkan_device
                    .device
                    .video_queue_ext
                    .cmd_control_video_coding_khr(cmd_buffer.buffer(), &control_info)
            };
        }

        // Select a free DPB slot for the current picture without committing its active bit yet;
        // the bit is committed after `decode_queues.submit` succeeds (and only for reference pictures).
        let new_reference_slot_index = video_session_resources
            .decoding_images
            .next_free_slot()?;

        let new_reference_slot_std_reference_info = C::setup_reference_info(decode_information);
        let mut new_reference_slot_dpb_slot_info =
            C::dpb_slot_info(&new_reference_slot_std_reference_info);

        let new_reference_slot_video_picture_resource_info = video_session_resources
            .decoding_images
            .video_resource_info(new_reference_slot_index)
            .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;

        let setup_reference_slot = vk::VideoReferenceSlotInfoKHR::default()
            .picture_resource(new_reference_slot_video_picture_resource_info)
            .slot_index(new_reference_slot_index as i32)
            .push_next(&mut new_reference_slot_dpb_slot_info);

        // Prepare the active reference slots list, picture info, and issue the decode command
        // in an inner scope so all Vulkan borrow-checked slices drop before returning `self`.
        let (target_image, target_layer) = {
            let reference_slots = video_session_resources
                .decoding_images
                .reference_slot_info();

            let references = C::reference_pictures(decode_information);
            let mut references_dpb_slot_info: Vec<C::DpbSlotInfo<'_>> = references
                .iter()
                .map(|(_, ref_info)| C::dpb_slot_info(ref_info))
                .collect();

            let pic_reference_slots = Self::prepare_reference_list_slot_info(
                &self.reference_id_to_dpb_slot_index,
                &reference_slots,
                &references,
                &mut references_dpb_slot_info,
            )?;

            // Prepare codec-specific picture info (including DPB slot indices for HEVC RPS).
            let picture_info_data = C::picture_info_data(
                decode_information,
                reset_session,
                &self.reference_id_to_dpb_slot_index,
            )?;
            let mut codec_picture_info = C::picture_info(&picture_info_data);

            let dst_picture_resource_info = video_session_resources
                .decoding_images
                .target_picture_resource_info(new_reference_slot_index)
                .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;

            // Fill out the final struct and issue the decode command.
            let decode_info = vk::VideoDecodeInfoKHR::default()
                .src_buffer(*buffer.buffer)
                .src_buffer_offset(0)
                .src_buffer_range(size)
                .dst_picture_resource(dst_picture_resource_info)
                .setup_reference_slot(&setup_reference_slot)
                .reference_slots(&pic_reference_slots)
                .push_next(&mut codec_picture_info);

            if let Some(query) = result_query.as_ref() {
                query.begin_query(cmd_buffer.buffer());
            }

            unsafe {
                self.decoding_device
                    .vulkan_device
                    .device
                    .video_decode_queue_ext
                    .cmd_decode_video_khr(cmd_buffer.buffer(), &decode_info)
            };

            if let Some(query) = result_query.as_ref() {
                query.end_query(cmd_buffer.buffer());
            }

            // Image and layer used for copying out the decoded picture later.
            video_session_resources
                .decoding_images
                .target_info(new_reference_slot_index)
        };

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .video_queue_ext
                .cmd_end_video_coding_khr(
                    cmd_buffer.buffer(),
                    &vk::VideoEndCodingInfoKHR::default(),
                )
        };

        let decode_wait_value = self.decoding_device.decode_queues.submit(
            cmd_buffer.end()?,
            &mut self.tracker.semaphore_tracker,
            SubmitSync::WaitOnPrevious {
                wait_stages: vk::PipelineStageFlags2::ALL_COMMANDS,
                additional_wait: None,
            },
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::Decode,
        )?;

        let wait_guard = TimelineWaitGuard::new(
            self.tracker.semaphore_tracker.semaphore.clone(),
            decode_wait_value,
            Some(self.tracker.command_buffer_pools.clone()),
        );

        // Commit session initialization and DPB bookkeeping only after submission succeeds.
        video_session_resources.initialized = true;
        if C::retains_reference_slot(decode_information) {
            video_session_resources
                .decoding_images
                .mark_slot_active(new_reference_slot_index);
            self.reference_id_to_dpb_slot_index
                .insert(reference_id, new_reference_slot_index);
            self.last_non_reference_id = None;
        } else {
            self.last_non_reference_id = Some(reference_id);
        }

        let in_flight_resources = InFlightDecodeResources {
            _video_session_params: video_session_resources
                .parameters_manager
                .parameters
                .clone(),
            _video_session: video_session_resources.video_session.clone(),
            _dpb_image_with_view: video_session_resources
                .decoding_images
                .dpb_image_with_view(),
            _dst_image_with_view: video_session_resources
                .decoding_images
                .dst_image_with_view(),
            input_buffer: Some(buffer),
        };

        let metadata = C::decode_result_metadata(decode_information, reset_session, &picture_meta);

        Ok(DecodeSubmission {
            wait_guard,
            decode_result: DecodeResult {
                frame: DecodeSubmissionImageInfo {
                    image: target_image,
                    layer: target_layer as u32,
                },
                metadata,
            },
            decode_wait_value,
            result_query,
            in_flight_resources,
            decoder: self,
        })
    }

    /// Makes the frame copied at `value` safe for the wgpu queue: waits for it
    /// here ([`crate::parameters::WgpuOutputWait::Cpu`]), or adds the wait to
    /// the queue. Returns what the frame's texture holds until it is dropped.
    #[cfg(feature = "wgpu")]
    fn wgpu_queue_wait(
        &mut self,
        wgpu_queue: &wgpu::Queue,
        value: SemaphoreWaitValue,
    ) -> Result<Option<Arc<WgpuQueueWaitSemaphore>>, VulkanDecoderError> {
        if self.cpu_output_wait {
            self.tracker
                .semaphore_tracker
                .semaphore
                .wait(value, u64::MAX)?;
            return Ok(None);
        }
        let wait_semaphore = self
            .wgpu_wait_semaphore
            .get_or_insert_with(|| {
                Arc::new(WgpuQueueWaitSemaphore::new(
                    self.tracker.semaphore_tracker.semaphore.clone(),
                    wgpu_queue.clone(),
                ))
            })
            .clone();
        wait_semaphore.add_wait(value, vk::PipelineStageFlags::ALL_COMMANDS);
        Ok(Some(wait_semaphore))
    }

    #[cfg(feature = "wgpu")]
    fn output_to_wgpu_texture(
        &mut self,
        wgpu_device: &wgpu::Device,
        wgpu_queue: &wgpu::Queue,
        decode_output: &DecodeResult<DecodeSubmissionImageInfo>,
    ) -> Result<(crate::VideoTexture, SemaphoreWaitValue), VulkanDecoderError> {
        match decode_output.metadata.pixel_format {
            PixelFormat::Nv12 => {
                let (texture, wait_value) =
                    self.output_nv12_to_wgpu_texture(wgpu_device, wgpu_queue, decode_output)?;
                Ok((crate::VideoTexture::from_nv12_texture(texture), wait_value))
            }
            PixelFormat::P010 => {
                self.output_p010_to_wgpu_texture(wgpu_device, wgpu_queue, decode_output)
            }
        }
    }

    #[cfg(feature = "wgpu")]
    fn output_nv12_to_wgpu_texture(
        &mut self,
        wgpu_device: &wgpu::Device,
        wgpu_queue: &wgpu::Queue,
        decode_output: &DecodeResult<DecodeSubmissionImageInfo>,
    ) -> Result<(wgpu::Texture, SemaphoreWaitValue), VulkanDecoderError> {
        use wgpu::hal::vulkan::Api as VkApi;

        let Some(hal_device) = (unsafe { wgpu_device.as_hal::<VkApi>() }) else {
            return Err(VulkanDecoderError::VulkanDecoderUnsupported);
        };

        let width = decode_output.metadata.cropped_width;
        let height = decode_output.metadata.cropped_height;
        if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "NV12 cropped dimensions {width}x{height} must be non-zero even numbers"
            )));
        }

        let copy_extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let crop_offset_x = i32::try_from(decode_output.metadata.crop_offset_x).map_err(|_| {
            VulkanDecoderError::InvalidInputData("crop_offset_x overflows i32".into())
        })?;
        let crop_offset_y = i32::try_from(decode_output.metadata.crop_offset_y).map_err(|_| {
            VulkanDecoderError::InvalidInputData("crop_offset_y overflows i32".into())
        })?;

        let transfer_family = self.decoding_device.queues.transfer.family_index as u32;
        let wgpu_family = self.decoding_device.queues.wgpu.family_index as u32;
        let queue_indices = [transfer_family, wgpu_family];

        let mut create_info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(copy_extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .initial_layout(vk::ImageLayout::UNDEFINED);
        create_info = if transfer_family != wgpu_family {
            create_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&queue_indices)
        } else {
            create_info.sharing_mode(vk::SharingMode::EXCLUSIVE)
        };

        let image = Image::new(
            self.decoding_device.allocator.clone(),
            &create_info,
            self.tracker.image_layout_tracker.clone(),
            false,
        )?;

        let mut cmd_buffer = self.tracker.command_buffer_pools.transfer.begin_buffer()?;

        decode_output.frame.image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::COPY..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            decode_output.frame.layer,
        )?;

        image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
        )?;

        let copy_info = [
            vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: decode_output.frame.layer,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .src_offset(vk::Offset3D {
                    x: crop_offset_x,
                    y: crop_offset_y,
                    z: 0,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .dst_offset(vk::Offset3D::default())
                .extent(copy_extent),
            vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: decode_output.frame.layer,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .src_offset(vk::Offset3D {
                    x: crop_offset_x / 2,
                    y: crop_offset_y / 2,
                    z: 0,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .dst_offset(vk::Offset3D::default())
                .extent(vk::Extent3D {
                    width: copy_extent.width / 2,
                    height: copy_extent.height / 2,
                    ..copy_extent
                }),
        ];

        unsafe {
            self.decoding_device.vulkan_device.device.cmd_copy_image(
                cmd_buffer.buffer(),
                decode_output.frame.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                *image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy_info,
            );
        }

        let semaphore_wait_value = self.decoding_device.queues.transfer.submit(
            cmd_buffer.end()?,
            &mut self.tracker.semaphore_tracker,
            SubmitSync::WaitOnPrevious {
                wait_stages: vk::PipelineStageFlags2::ALL_COMMANDS,
                additional_wait: None,
            },
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::DownloadImageToBuffer,
        )?;

        let mut transfer_guard = TimelineWaitGuard::new(
            self.tracker.semaphore_tracker.semaphore.clone(),
            semaphore_wait_value,
            Some(self.tracker.command_buffer_pools.clone()),
        );
        let wait_semaphore = self.wgpu_queue_wait(wgpu_queue, semaphore_wait_value)?;
        transfer_guard.disarm();

        let image = Arc::new(image);
        let image_clone = image.clone();

        let hal_texture = unsafe {
            hal_device.texture_from_raw(
                **image,
                &wgpu::hal::TextureDescriptor {
                    label: Some("vulkan video output texture"),
                    usage: wgpu::TextureUses::RESOURCE
                        | wgpu::TextureUses::COPY_DST
                        | wgpu::TextureUses::COPY_SRC,
                    memory_flags: wgpu::hal::MemoryFlags::empty(),
                    size: wgpu::Extent3d {
                        width: copy_extent.width,
                        height: copy_extent.height,
                        depth_or_array_layers: copy_extent.depth,
                    },
                    dimension: wgpu::TextureDimension::D2,
                    sample_count: 1,
                    view_formats: Vec::new(),
                    format: wgpu::TextureFormat::NV12,
                    mip_level_count: 1,
                },
                Some(Box::new(move || {
                    drop(wait_semaphore);
                    drop(image_clone);
                })),
                wgpu::hal::vulkan::TextureMemory::External,
            )
        };

        let wgpu_texture = unsafe {
            wgpu_device.create_texture_from_hal::<VkApi>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("vulkan video output texture"),
                    usage: wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    size: wgpu::Extent3d {
                        width: copy_extent.width,
                        height: copy_extent.height,
                        depth_or_array_layers: copy_extent.depth,
                    },
                    dimension: wgpu::TextureDimension::D2,
                    sample_count: 1,
                    view_formats: &[],
                    format: wgpu::TextureFormat::NV12,
                    mip_level_count: 1,
                },
                wgpu::TextureUses::COPY_DST,
            )
        };

        Ok((wgpu_texture, semaphore_wait_value))
    }

    #[cfg(feature = "wgpu")]
    fn output_p010_to_wgpu_texture(
        &mut self,
        wgpu_device: &wgpu::Device,
        wgpu_queue: &wgpu::Queue,
        decode_output: &DecodeResult<DecodeSubmissionImageInfo>,
    ) -> Result<(crate::VideoTexture, SemaphoreWaitValue), VulkanDecoderError> {
        use wgpu::hal::vulkan::Api as VkApi;

        if !wgpu_device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return Err(VulkanDecoderError::UnsupportedProfile(
                "wgpu device is missing TEXTURE_FORMAT_16BIT_NORM required for 10-bit P010 output"
                    .into(),
            ));
        }

        let Some(hal_device) = (unsafe { wgpu_device.as_hal::<VkApi>() }) else {
            return Err(VulkanDecoderError::VulkanDecoderUnsupported);
        };

        let width = decode_output.metadata.cropped_width;
        let height = decode_output.metadata.cropped_height;
        if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "P010 cropped dimensions {width}x{height} must be non-zero even numbers"
            )));
        }

        let crop_offset_x = i32::try_from(decode_output.metadata.crop_offset_x).map_err(|_| {
            VulkanDecoderError::InvalidInputData("crop_offset_x overflows i32".into())
        })?;
        let crop_offset_y = i32::try_from(decode_output.metadata.crop_offset_y).map_err(|_| {
            VulkanDecoderError::InvalidInputData("crop_offset_y overflows i32".into())
        })?;

        let y_extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let uv_extent = vk::Extent3D {
            width: width / 2,
            height: height / 2,
            depth: 1,
        };

        let transfer_family = self.decoding_device.queues.transfer.family_index as u32;
        let wgpu_family = self.decoding_device.queues.wgpu.family_index as u32;
        let queue_indices = [transfer_family, wgpu_family];

        let create_plane_image =
            |format: vk::Format, extent: vk::Extent3D| -> Result<Image, VulkanDecoderError> {
                let mut create_info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                create_info = if transfer_family != wgpu_family {
                    create_info
                        .sharing_mode(vk::SharingMode::CONCURRENT)
                        .queue_family_indices(&queue_indices)
                } else {
                    create_info.sharing_mode(vk::SharingMode::EXCLUSIVE)
                };

                Ok(Image::new(
                    self.decoding_device.allocator.clone(),
                    &create_info,
                    self.tracker.image_layout_tracker.clone(),
                    false,
                )?)
            };

        // Per Vulkan's "Compatible Formats of Planes of Multi-Planar Formats" table,
        // G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 plane 0 is R10X6_UNORM_PACK16 (16-bit,
        // size-compatible with R16_UNORM) and plane 1 is R10X6G10X6_UNORM_2PACK16 (32-bit,
        // size-compatible with R16G16_UNORM).
        let y_image = create_plane_image(vk::Format::R16_UNORM, y_extent)?;
        let uv_image = create_plane_image(vk::Format::R16G16_UNORM, uv_extent)?;

        let mut cmd_buffer = self.tracker.command_buffer_pools.transfer.begin_buffer()?;

        decode_output.frame.image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::COPY..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            decode_output.frame.layer,
        )?;

        y_image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
        )?;

        uv_image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
        )?;

        let y_copy = vk::ImageCopy::default()
            .src_subresource(vk::ImageSubresourceLayers {
                base_array_layer: decode_output.frame.layer,
                mip_level: 0,
                layer_count: 1,
                aspect_mask: vk::ImageAspectFlags::PLANE_0,
            })
            .src_offset(vk::Offset3D {
                x: crop_offset_x,
                y: crop_offset_y,
                z: 0,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                base_array_layer: 0,
                mip_level: 0,
                layer_count: 1,
                aspect_mask: vk::ImageAspectFlags::COLOR,
            })
            .dst_offset(vk::Offset3D::default())
            .extent(y_extent);

        let uv_copy = vk::ImageCopy::default()
            .src_subresource(vk::ImageSubresourceLayers {
                base_array_layer: decode_output.frame.layer,
                mip_level: 0,
                layer_count: 1,
                aspect_mask: vk::ImageAspectFlags::PLANE_1,
            })
            .src_offset(vk::Offset3D {
                x: crop_offset_x / 2,
                y: crop_offset_y / 2,
                z: 0,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                base_array_layer: 0,
                mip_level: 0,
                layer_count: 1,
                aspect_mask: vk::ImageAspectFlags::COLOR,
            })
            .dst_offset(vk::Offset3D::default())
            .extent(uv_extent);

        unsafe {
            self.decoding_device.vulkan_device.device.cmd_copy_image(
                cmd_buffer.buffer(),
                decode_output.frame.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                *y_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&y_copy),
            );
            self.decoding_device.vulkan_device.device.cmd_copy_image(
                cmd_buffer.buffer(),
                decode_output.frame.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                *uv_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&uv_copy),
            );
        }

        let semaphore_wait_value = self.decoding_device.queues.transfer.submit(
            cmd_buffer.end()?,
            &mut self.tracker.semaphore_tracker,
            SubmitSync::WaitOnPrevious {
                wait_stages: vk::PipelineStageFlags2::ALL_COMMANDS,
                additional_wait: None,
            },
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::DownloadImageToBuffer,
        )?;

        let mut transfer_guard = TimelineWaitGuard::new(
            self.tracker.semaphore_tracker.semaphore.clone(),
            semaphore_wait_value,
            Some(self.tracker.command_buffer_pools.clone()),
        );
        let wait_semaphore = self.wgpu_queue_wait(wgpu_queue, semaphore_wait_value)?;
        transfer_guard.disarm();

        let wrap_plane = |image: Image,
                          extent: vk::Extent3D,
                          format: wgpu::TextureFormat,
                          label: &'static str,
                          wait_semaphore: Option<Arc<WgpuQueueWaitSemaphore>>|
         -> wgpu::Texture {
            let size = wgpu::Extent3d {
                width: extent.width,
                height: extent.height,
                depth_or_array_layers: extent.depth,
            };
            let image = Arc::new(image);
            let image_clone = image.clone();

            let hal_texture = unsafe {
                hal_device.texture_from_raw(
                    **image,
                    &wgpu::hal::TextureDescriptor {
                        label: Some(label),
                        usage: wgpu::TextureUses::RESOURCE
                            | wgpu::TextureUses::COPY_DST
                            | wgpu::TextureUses::COPY_SRC,
                        memory_flags: wgpu::hal::MemoryFlags::empty(),
                        size,
                        dimension: wgpu::TextureDimension::D2,
                        sample_count: 1,
                        view_formats: Vec::new(),
                        format,
                        mip_level_count: 1,
                    },
                    Some(Box::new(move || {
                        drop(wait_semaphore);
                        drop(image_clone);
                    })),
                    wgpu::hal::vulkan::TextureMemory::External,
                )
            };

            unsafe {
                wgpu_device.create_texture_from_hal::<VkApi>(
                    hal_texture,
                    &wgpu::TextureDescriptor {
                        label: Some(label),
                        usage: wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                        size,
                        dimension: wgpu::TextureDimension::D2,
                        sample_count: 1,
                        view_formats: &[],
                        format,
                        mip_level_count: 1,
                    },
                    wgpu::TextureUses::COPY_DST,
                )
            }
        };

        let y_texture = wrap_plane(
            y_image,
            y_extent,
            wgpu::TextureFormat::R16Unorm,
            "vulkan video output y plane texture",
            wait_semaphore.clone(),
        );
        let uv_texture = wrap_plane(
            uv_image,
            uv_extent,
            wgpu::TextureFormat::Rg16Unorm,
            "vulkan video output uv plane texture",
            wait_semaphore,
        );

        Ok((
            crate::VideoTexture::from_planes(y_texture, uv_texture),
            semaphore_wait_value,
        ))
    }

    fn output_to_buffer(
        &mut self,
        decode_output: &DecodeResult<DecodeSubmissionImageInfo>,
    ) -> Result<(Buffer, SemaphoreWaitValue), VulkanDecoderError> {
        let extent = vk::Extent3D {
            width: decode_output.metadata.cropped_width,
            height: decode_output.metadata.cropped_height,
            depth: 1,
        };
        let crop_offset = vk::Offset2D {
            x: i32::try_from(decode_output.metadata.crop_offset_x).map_err(|_| {
                VulkanDecoderError::InvalidInputData("crop_offset_x overflows i32".into())
            })?,
            y: i32::try_from(decode_output.metadata.crop_offset_y).map_err(|_| {
                VulkanDecoderError::InvalidInputData("crop_offset_y overflows i32".into())
            })?,
        };
        self.copy_image_to_buffer(
            &decode_output.frame.image,
            extent,
            crop_offset,
            decode_output.frame.layer,
            decode_output.metadata.pixel_format,
        )
    }

    fn prepare_reference_list_slot_info<'b, 'c: 'b>(
        reference_id_to_dpb_slot_index: &FxHashMap<ReferenceId, usize>,
        reference_slots: &'b [vk::VideoReferenceSlotInfoKHR<'b>],
        references: &[(ReferenceId, C::StdReferenceInfo)],
        references_dpb_slot_info: &'b mut [C::DpbSlotInfo<'c>],
    ) -> Result<Vec<vk::VideoReferenceSlotInfoKHR<'b>>, VulkanDecoderError> {
        let mut pic_reference_slots: Vec<vk::VideoReferenceSlotInfoKHR<'b>> = Vec::new();
        for ((ref_id, _), dpb_slot_info) in
            references.iter().zip(references_dpb_slot_info.iter_mut())
        {
            let i = *reference_id_to_dpb_slot_index
                .get(ref_id)
                .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;

            let reference = *reference_slots
                .get(i)
                .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;

            if reference.slot_index < 0 || reference.p_picture_resource.is_null() {
                return Err(VulkanDecoderError::NonExistentReferenceRequested);
            }

            let reference = reference.push_next(dpb_slot_info);

            if pic_reference_slots
                .iter()
                .all(|r| r.slot_index != reference.slot_index)
            {
                pic_reference_slots.push(reference);
            }
        }

        Ok(pic_reference_slots)
    }

    fn copy_image_to_buffer(
        &mut self,
        image: &Image,
        dimensions: vk::Extent3D,
        crop_offset: vk::Offset2D,
        layer: u32,
        pixel_format: PixelFormat,
    ) -> Result<(Buffer, SemaphoreWaitValue), VulkanDecoderError> {
        if dimensions.width < 2
            || dimensions.height < 2
            || dimensions.width % 2 != 0
            || dimensions.height % 2 != 0
        {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "cropped dimensions {}x{} must be non-zero even numbers for 4:2:0",
                dimensions.width, dimensions.height
            )));
        }

        let mut cmd_buffer = self.tracker.command_buffer_pools.transfer.begin_buffer()?;

        image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::COPY..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            layer,
        )?;

        let y_plane_size = pixel_format
            .y_plane_byte_size(dimensions.width, dimensions.height)
            .ok_or_else(|| {
                VulkanDecoderError::InvalidInputData("frame dimensions overflow byte size".into())
            })?;
        let total_size = pixel_format
            .frame_byte_size_u64(dimensions.width, dimensions.height)
            .ok_or_else(|| {
                VulkanDecoderError::InvalidInputData("frame dimensions overflow byte size".into())
            })?;

        let dst_buffer = Buffer::new_transfer(
            self.decoding_device.allocator.clone(),
            total_size,
            TransferDirection::GpuToMem,
        )?;

        let copy_info = [
            vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    mip_level: 0,
                    layer_count: 1,
                    base_array_layer: layer,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .image_offset(vk::Offset3D {
                    x: crop_offset.x,
                    y: crop_offset.y,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: dimensions.width,
                    height: dimensions.height,
                    depth: 1,
                })
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0),
            vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    mip_level: 0,
                    layer_count: 1,
                    base_array_layer: layer,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .image_offset(vk::Offset3D {
                    x: crop_offset.x / 2,
                    y: crop_offset.y / 2,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: dimensions.width / 2,
                    height: dimensions.height / 2,
                    depth: 1,
                })
                .buffer_offset(y_plane_size)
                .buffer_row_length(0)
                .buffer_image_height(0),
        ];

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .cmd_copy_image_to_buffer(
                    cmd_buffer.buffer(),
                    **image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    *dst_buffer,
                    &copy_info,
                )
        };

        let wait_value = self.decoding_device.queues.transfer.submit(
            cmd_buffer.end()?,
            &mut self.tracker.semaphore_tracker,
            SubmitSync::WaitOnPrevious {
                wait_stages: vk::PipelineStageFlags2::ALL_COMMANDS,
                additional_wait: None,
            },
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::DownloadImageToBuffer,
        )?;

        Ok((dst_buffer, wait_value))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VulkanDecoderError {
    #[error("Vulkan error: {0}")]
    VkError(#[from] vk::Result),

    #[error("The device does not support vulkan decoding")]
    VulkanDecoderUnsupported,

    #[error("Unsupported video profile: {0}")]
    UnsupportedProfile(String),

    #[error(
        "A NALU requiring a session received before a session was created (probably before receiving first SPS)"
    )]
    NoSession,

    #[error(
        "A picture which is not in the decoded pictures buffer was requested as a reference picture"
    )]
    NonExistentReferenceRequested,

    #[error("Invalid input data for the decoder: {0}.")]
    InvalidInputData(String),

    #[error("Monochrome video is not supported")]
    MonochromeChromaFormatUnsupported,

    #[error("H264 parser error: {0}")]
    ParserError(#[from] ParserErrorH264),

    #[error("H265 parser error: {0}")]
    ParserErrorH265(#[from] ParserErrorH265),

    #[error("Reference management error: {0}")]
    ReferenceManagementError(#[from] ReferenceManagementError),

    #[error(transparent)]
    VulkanCommonError(#[from] VulkanCommonError),
}

impl From<VulkanDecoderError> for VideoDecoderError {
    fn from(err: VulkanDecoderError) -> Self {
        match err {
            VulkanDecoderError::VulkanDecoderUnsupported => VideoDecoderError::DecoderUnsupported,
            VulkanDecoderError::UnsupportedProfile(msg) => {
                VideoDecoderError::UnsupportedProfile(msg)
            }
            VulkanDecoderError::InvalidInputData(err_msg) => {
                VideoDecoderError::InvalidInputData(err_msg)
            }
            VulkanDecoderError::ParserError(err) => VideoDecoderError::ParserError(err),
            VulkanDecoderError::ParserErrorH265(err) => VideoDecoderError::ParserErrorH265(err),
            VulkanDecoderError::ReferenceManagementError(err) => {
                VideoDecoderError::ReferenceManagementError(err)
            }
            VulkanDecoderError::VkError(_)
            | VulkanDecoderError::NoSession
            | VulkanDecoderError::NonExistentReferenceRequested
            | VulkanDecoderError::MonochromeChromaFormatUnsupported
            | VulkanDecoderError::VulkanCommonError(_) => Self::BackendError(VideoBackendError {
                message: err.to_string(),
                source: Box::new(err),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ImageModifiers {
    pub(crate) create_flags: vk::ImageCreateFlags,
    pub(crate) usage_flags: vk::ImageUsageFlags,
    pub(crate) additional_queue_index: usize,
}

pub(crate) enum DecoderTrackerWaitState {
    NewDecodingImagesLayoutTransition,
    Decode,
    DownloadImageToBuffer,
    #[cfg_attr(not(feature = "transcoder"), allow(dead_code))]
    ExternalProcessing,
}

pub(crate) struct DecoderTrackerKind {}

impl TrackerKind for DecoderTrackerKind {
    type WaitState = DecoderTrackerWaitState;

    type CommandBufferPools = DecoderCommandBufferPools;
}

#[derive(Clone)]
pub(crate) struct DecoderCommandBufferPools {
    decode: CommandBufferPool,
    transfer: CommandBufferPool,
}

impl CommandBufferPoolStorage for DecoderCommandBufferPools {
    fn mark_submitted_as_free(&self, last_waited_for: SemaphoreWaitValue) {
        self.decode.mark_submitted_as_free(last_waited_for);
        self.transfer.mark_submitted_as_free(last_waited_for);
    }
}

pub(crate) type DecoderTracker = Tracker<DecoderTrackerKind>;

pub(crate) struct DecodeSubmissionImageInfo {
    pub(crate) image: Arc<Image>,
    pub(crate) layer: u32,
}

/// Waits on a submitted timeline value when dropped while still armed, protecting in-flight GPU
/// resources on error paths after a queue submission succeeds.
pub(crate) struct TimelineWaitGuard {
    semaphore: Arc<TimelineSemaphore>,
    wait_value: SemaphoreWaitValue,
    command_buffer_pools: Option<DecoderCommandBufferPools>,
    armed: bool,
}

impl TimelineWaitGuard {
    pub(crate) fn new(
        semaphore: Arc<TimelineSemaphore>,
        wait_value: SemaphoreWaitValue,
        command_buffer_pools: Option<DecoderCommandBufferPools>,
    ) -> Self {
        Self {
            semaphore,
            wait_value,
            command_buffer_pools,
            armed: true,
        }
    }

    pub(crate) fn update_wait_value(&mut self, wait_value: SemaphoreWaitValue) {
        self.wait_value = wait_value;
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TimelineWaitGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Err(err) = self.semaphore.wait(self.wait_value, u64::MAX) {
            error!("Failed to wait for in-flight submission on error path: {err}");
        } else if let Some(pools) = &self.command_buffer_pools {
            pools.mark_submitted_as_free(self.wait_value);
        }
    }
}

/// Vulkan resources that must be kept alive while a decode submission is in flight.
pub(crate) struct InFlightDecodeResources {
    // `_video_session_params` must be dropped before `_video_session` because
    // `VkVideoSessionParametersKHR` is a child of `VkVideoSessionKHR`.
    _video_session_params: Arc<VideoSessionParameters>,
    _video_session: Arc<VideoSession>,
    _dpb_image_with_view: Arc<ImageWithView>,
    _dst_image_with_view: Option<Arc<ImageWithView>>,
    input_buffer: Option<DecodeInputBuffer>,
}

impl Drop for InFlightDecodeResources {
    fn drop(&mut self) {
        let Some(input_buffer) = self.input_buffer.take() else {
            return;
        };
        input_buffer.release_to_pool();
    }
}

pub(crate) struct DecodeSubmission<'borrow, 'decoder, C: DecodeCodec> {
    // Dropped first if `DecodeSubmission` is dropped without completing, ensuring the GPU has
    // finished reading `result_query` and `in_flight_resources` before they are released.
    wait_guard: TimelineWaitGuard,
    pub(crate) decode_result: DecodeResult<DecodeSubmissionImageInfo>,
    pub(crate) decode_wait_value: SemaphoreWaitValue,
    pub(crate) decoder: &'borrow mut VulkanDecoder<'decoder, C>,
    pub(crate) result_query: Option<ResultQuery<vk::QueryResultStatusKHR>>,
    pub(crate) in_flight_resources: InFlightDecodeResources,
}

impl<C: DecodeCodec> DecodeSubmission<'_, '_, C> {
    #[cfg(feature = "transcoder")]
    pub(crate) fn into_in_flight(
        mut self,
        wait_value: SemaphoreWaitValue,
    ) -> (
        TimelineWaitGuard,
        Option<ResultQuery<vk::QueryResultStatusKHR>>,
        InFlightDecodeResources,
    ) {
        self.wait_guard.update_wait_value(wait_value);
        (self.wait_guard, self.result_query, self.in_flight_resources)
    }

    pub(crate) fn finish_without_output(self) -> (DownloadFrameSubmission<()>, SemaphoreWaitValue) {
        (
            DownloadFrameSubmission {
                wait_guard: self.wait_guard,
                frame: (),
                decode_metadata: self.decode_result.metadata,
                result_query: self.result_query,
                _in_flight_resources: self.in_flight_resources,
            },
            self.decode_wait_value,
        )
    }

    pub(crate) fn download_to_buffer(
        mut self,
    ) -> Result<(DownloadFrameSubmission<Buffer>, SemaphoreWaitValue), VulkanDecoderError> {
        let (buffer, wait_value) = self.decoder.output_to_buffer(&self.decode_result)?;
        self.wait_guard.update_wait_value(wait_value);

        Ok((
            DownloadFrameSubmission {
                wait_guard: self.wait_guard,
                frame: buffer,
                decode_metadata: self.decode_result.metadata,
                result_query: self.result_query,
                _in_flight_resources: self.in_flight_resources,
            },
            wait_value,
        ))
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn download_to_wgpu_texture(
        mut self,
        wgpu_device: &wgpu::Device,
        wgpu_queue: &wgpu::Queue,
    ) -> Result<
        (
            DownloadFrameSubmission<crate::VideoTexture>,
            SemaphoreWaitValue,
        ),
        VulkanDecoderError,
    > {
        let (texture, wait_value) =
            self.decoder
                .output_to_wgpu_texture(wgpu_device, wgpu_queue, &self.decode_result)?;
        self.wait_guard.update_wait_value(wait_value);

        Ok((
            DownloadFrameSubmission {
                wait_guard: self.wait_guard,
                frame: texture,
                decode_metadata: self.decode_result.metadata,
                result_query: self.result_query,
                _in_flight_resources: self.in_flight_resources,
            },
            wait_value,
        ))
    }
}

pub(crate) struct DownloadFrameSubmission<T> {
    // Dropped first if the submission is never handed off to / completed by the waiter thread,
    // ensuring `frame`, `result_query`, and `_in_flight_resources` are not released while in use.
    wait_guard: TimelineWaitGuard,
    pub(crate) frame: T,
    pub(crate) decode_metadata: DecodeResultMetadata,
    pub(crate) result_query: Option<ResultQuery<vk::QueryResultStatusKHR>>,
    pub(crate) _in_flight_resources: InFlightDecodeResources,
}

impl DownloadFrameSubmission<Buffer> {
    /// ## Safety
    /// the submission must finish before this method can be called
    pub(crate) unsafe fn output_to_bytes(
        mut self,
    ) -> Result<DecodeResult<RawFrameData>, VulkanDecoderError> {
        let metadata = self.decode_metadata;
        let width = metadata.cropped_width;
        let height = metadata.cropped_height;
        let byte_size = metadata
            .pixel_format
            .frame_byte_size(width, height)
            .ok_or_else(|| {
                VulkanDecoderError::InvalidInputData("frame dimensions overflow byte size".into())
            })?;

        let data = unsafe { self.frame.download_data_from_buffer(byte_size)? };

        Ok(DecodeResult {
            frame: RawFrameData {
                frame: data,
                width,
                height,
                format: metadata.pixel_format,
            },
            metadata,
        })
    }
}

impl<T> DownloadFrameSubmission<T> {
    pub(crate) fn mark_completed(&mut self) {
        self.wait_guard.disarm();
    }

    pub(crate) fn check_decode_results(&self) -> Result<(), VulkanDecoderError> {
        let Some(query) = &self.result_query else {
            return Ok(());
        };
        Ok(query.check_results_blocking()?)
    }
}

impl From<DecoderUsage> for vk::VideoDecodeUsageFlagsKHR {
    fn from(usage: DecoderUsage) -> Self {
        match usage {
            DecoderUsage::Default => Self::DEFAULT,
            DecoderUsage::Transcoding => Self::TRANSCODING,
            DecoderUsage::Offline => Self::OFFLINE,
            DecoderUsage::Streaming => Self::STREAMING,
        }
    }
}
