use std::{
    sync::{Arc, Mutex, atomic::Ordering},
    time::Duration,
};

#[cfg(feature = "wgpu")]
use crate::VideoTexture;
use crate::{
    DecoderEvent, OutputFrame, RawFrameData,
    backends::vulkan::{
        VulkanDecoder,
        codec::h265::H265Codec,
        vulkan_decoder::{
            DecodeSubmission, DownloadFrameSubmission, ImageModifiers, VulkanDecoderError,
        },
        vulkan_device::DecodingDevice,
        waiter_thread::{SubmissionTracker, WaiterThreadHandle},
        wrappers::{Buffer, CommandBufferPoolStorage},
    },
    decoders::{EventProcessorH265, VideoDecoderBackend, VideoDecoderError},
    device::DecoderParametersH265,
    frame_sorter::{DecodeResult, FrameFlushBehavior, FrameSorter},
    parser::h265::{
        AccessUnitH265, ParserH265, ParserOptionsH265, reference_manager::DecoderInstructionH265,
    },
};

pub(crate) struct VulkanDecoderH265 {
    decoder: VulkanDecoder<'static, H265Codec>,
    event_processor: EventProcessorH265,
}

impl VulkanDecoderH265 {
    pub(crate) fn new(
        decoding_device: Arc<DecodingDevice<H265Codec>>,
        parameters: DecoderParametersH265,
        image_modifiers: ImageModifiers,
    ) -> Result<Self, VulkanDecoderError> {
        let decoder = VulkanDecoder::new(
            decoding_device,
            parameters.usage_flags,
            image_modifiers,
            parameters.max_in_flight_submissions.max(1),
        )?;

        Ok(Self {
            decoder,
            event_processor: EventProcessorH265::new(
                ParserH265::with_options(ParserOptionsH265 {
                    input_format: parameters.bytestream_format,
                }),
                parameters.corrupted_state_handling,
            ),
        })
    }

    pub(crate) fn process_event(
        &mut self,
        event: DecoderEvent<'_, AccessUnitH265>,
    ) -> Result<Vec<DecoderInstructionH265>, VideoDecoderError> {
        self.event_processor.process_event(event)
    }

    pub(crate) fn decode(
        &mut self,
        instruction: DecoderInstructionH265,
    ) -> Result<Option<DecodeSubmission<'_, 'static, H265Codec>>, VulkanDecoderError> {
        self.decoder.decode(instruction.into())
    }
}

pub(crate) struct VulkanBytesDecoderH265 {
    decoder: VulkanDecoderH265,
    submission_tracker: SubmissionTracker,
    output: Arc<Mutex<BytesOutput>>,
}

struct BytesOutput {
    frame_sorter: FrameSorter<RawFrameData>,
    on_frame_callback: Box<dyn FnMut(OutputFrame<RawFrameData>) + Send>,
}

impl VulkanBytesDecoderH265 {
    pub(crate) fn new(
        decoding_device: Arc<DecodingDevice<H265Codec>>,
        parameters: DecoderParametersH265,
        on_frame_callback: Box<dyn FnMut(OutputFrame<RawFrameData>) + Send>,
        waiter_thread: Arc<WaiterThreadHandle>,
    ) -> Result<Self, VulkanDecoderError> {
        let transfer_queue_idx = decoding_device.queues.transfer.family_index;
        let decoder = VulkanDecoderH265::new(
            decoding_device,
            parameters,
            ImageModifiers {
                additional_queue_index: transfer_queue_idx,
                create_flags: Default::default(),
                usage_flags: Default::default(),
            },
        )?;
        let submission_tracker = SubmissionTracker::new(
            decoder.decoder.tracker.semaphore_tracker.semaphore.clone(),
            waiter_thread,
            parameters.max_in_flight_submissions as usize,
        );

        Ok(Self {
            decoder,
            submission_tracker,
            output: Arc::new(Mutex::new(BytesOutput {
                frame_sorter: FrameSorter::default(),
                on_frame_callback,
            })),
        })
    }

    fn download_frame(
        frame: DownloadFrameSubmission<Buffer>,
    ) -> Result<DecodeResult<RawFrameData>, VulkanDecoderError> {
        frame.check_decode_results()?;
        unsafe { frame.output_to_bytes() }
    }
}

impl VideoDecoderBackend<AccessUnitH265> for VulkanBytesDecoderH265 {
    fn process_event_bytes(
        &mut self,
        event: DecoderEvent<'_, AccessUnitH265>,
    ) -> Result<(), VideoDecoderError> {
        let flush = matches!(event, DecoderEvent::Flush);
        let instructions = self.decoder.process_event(event)?;

        for instruction in instructions {
            self.submission_tracker
                .wait_if_full(Duration::MAX)
                .map_err(VulkanDecoderError::from)?;

            let Some(submission) = self.decoder.decode(instruction)? else {
                continue;
            };

            if !submission.decode_result.metadata.output_frame {
                let flush_behavior = submission.decode_result.metadata.flush_behavior;
                let (mut frame, semaphore_wait_value) = submission.finish_without_output();
                let command_buffer_pools =
                    self.decoder.decoder.tracker.command_buffer_pools.clone();
                let decode_failed = self.decoder.event_processor.decode_failed_flag();
                let output = self.output.clone();
                self.submission_tracker
                    .submit(Duration::MAX, semaphore_wait_value, move || {
                        frame.mark_completed();
                        command_buffer_pools.mark_submitted_as_free(semaphore_wait_value);
                        if let Err(err) = frame.check_decode_results() {
                            tracing::debug!("H.265 non-output frame decoding failed: {err}");
                            decode_failed.store(true, Ordering::Relaxed);
                        }
                        if flush_behavior != FrameFlushBehavior::None
                            && let Ok(mut output) = output.lock()
                        {
                            output.apply_flush_without_output(flush_behavior);
                        }
                    })
                    .map_err(VulkanDecoderError::from)?;
                continue;
            }

            let (mut frame, semaphore_wait_value) = submission.download_to_buffer()?;
            let command_buffer_pools = self.decoder.decoder.tracker.command_buffer_pools.clone();
            let decode_failed = self.decoder.event_processor.decode_failed_flag();
            let output = self.output.clone();

            self.submission_tracker
                .submit(Duration::MAX, semaphore_wait_value, move || {
                    frame.mark_completed();
                    command_buffer_pools.mark_submitted_as_free(semaphore_wait_value);
                    let Ok(mut output) = output.lock() else {
                        return;
                    };
                    let frame = match VulkanBytesDecoderH265::download_frame(frame) {
                        Ok(frame) => frame,
                        Err(err) => {
                            tracing::debug!("H.265 frame decoding failed: {err}");
                            decode_failed.store(true, Ordering::Relaxed);
                            return;
                        }
                    };

                    output.send_frame(frame);
                })
                .map_err(VulkanDecoderError::from)?;
        }

        if flush {
            self.submission_tracker
                .wait_for_all(Duration::MAX)
                .map_err(VulkanDecoderError::from)?;

            let mut output = self.output.lock().unwrap();
            let frames = output.frame_sorter.flush();
            for frame in frames {
                (output.on_frame_callback)(frame);
            }
        }

        Ok(())
    }
}

impl BytesOutput {
    fn send_frame(&mut self, frame: DecodeResult<RawFrameData>) {
        let frames = self.frame_sorter.put(frame);
        for frame in frames {
            (self.on_frame_callback)(frame);
        }
    }

    fn apply_flush_without_output(&mut self, flush_behavior: FrameFlushBehavior) {
        let frames = self.frame_sorter.apply_flush_without_output(flush_behavior);
        for frame in frames {
            (self.on_frame_callback)(frame);
        }
    }
}

#[cfg(feature = "wgpu")]
pub(crate) struct VulkanWgpuTexturesDecoderH265 {
    decoder: VulkanDecoderH265,
    submission_tracker: SubmissionTracker,
    frame_sorter: FrameSorter<VideoTexture>,
    on_frame_callback: Box<dyn FnMut(OutputFrame<VideoTexture>) + Send>,
    wgpu_device: wgpu::Device,
    wgpu_queue: wgpu::Queue,
}

#[cfg(feature = "wgpu")]
impl VulkanWgpuTexturesDecoderH265 {
    pub(crate) fn new(
        decoding_device: Arc<DecodingDevice<H265Codec>>,
        parameters: DecoderParametersH265,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        on_frame_callback: Box<dyn FnMut(OutputFrame<VideoTexture>) + Send>,
        waiter_thread: Arc<WaiterThreadHandle>,
    ) -> Result<Self, VulkanDecoderError> {
        let transfer_queue_idx = decoding_device.queues.transfer.family_index;
        let mut decoder = VulkanDecoderH265::new(
            decoding_device,
            parameters,
            ImageModifiers {
                additional_queue_index: transfer_queue_idx,
                create_flags: Default::default(),
                usage_flags: Default::default(),
            },
        )?;
        decoder.decoder.cpu_output_wait =
            parameters.wgpu_output_wait == crate::parameters::WgpuOutputWait::Cpu;
        let submission_tracker = SubmissionTracker::new(
            decoder.decoder.tracker.semaphore_tracker.semaphore.clone(),
            waiter_thread,
            parameters.max_in_flight_submissions as usize,
        );

        Ok(Self {
            decoder,
            submission_tracker,
            frame_sorter: FrameSorter::default(),
            on_frame_callback,
            wgpu_device,
            wgpu_queue,
        })
    }
}

#[cfg(feature = "wgpu")]
impl crate::decoders::WgpuVideoDecoderBackend<AccessUnitH265> for VulkanWgpuTexturesDecoderH265 {
    fn process_event_textures(
        &mut self,
        event: DecoderEvent<'_, AccessUnitH265>,
    ) -> Result<(), VideoDecoderError> {
        let flush = matches!(event, DecoderEvent::Flush);
        let instructions = self.decoder.process_event(event)?;

        enum PendingOutput {
            Frame(DecodeResult<VideoTexture>),
            NonOutputFlush(FrameFlushBehavior),
        }

        let mut pending_outputs = Vec::new();
        for instruction in instructions {
            self.submission_tracker
                .wait_if_full(Duration::MAX)
                .map_err(VulkanDecoderError::from)?;

            let Some(submission) = self.decoder.decode(instruction)? else {
                continue;
            };

            if !submission.decode_result.metadata.output_frame {
                let flush_behavior = submission.decode_result.metadata.flush_behavior;
                let (mut frame, semaphore_wait_value) = submission.finish_without_output();
                let command_buffer_pools =
                    self.decoder.decoder.tracker.command_buffer_pools.clone();
                let decode_failed = self.decoder.event_processor.decode_failed_flag();
                self.submission_tracker
                    .submit(Duration::MAX, semaphore_wait_value, move || {
                        frame.mark_completed();
                        command_buffer_pools.mark_submitted_as_free(semaphore_wait_value);
                        if let Err(err) = frame.check_decode_results() {
                            tracing::debug!("H.265 non-output frame decoding failed: {err}");
                            decode_failed.store(true, Ordering::Relaxed);
                        }
                    })
                    .map_err(VulkanDecoderError::from)?;
                if flush_behavior != FrameFlushBehavior::None {
                    pending_outputs.push(PendingOutput::NonOutputFlush(flush_behavior));
                }
                continue;
            }

            let (mut frame, semaphore_wait_value) =
                submission.download_to_wgpu_texture(&self.wgpu_device, &self.wgpu_queue)?;

            let output_frame = DecodeResult {
                frame: frame.frame.clone(),
                metadata: frame.decode_metadata,
            };

            let command_buffer_pools = self.decoder.decoder.tracker.command_buffer_pools.clone();
            let decode_failed = self.decoder.event_processor.decode_failed_flag();

            self.submission_tracker
                .submit(Duration::MAX, semaphore_wait_value, move || {
                    frame.mark_completed();
                    command_buffer_pools.mark_submitted_as_free(semaphore_wait_value);
                    if let Err(err) = frame.check_decode_results() {
                        tracing::debug!("H.265 frame decoding failed: {err}");
                        decode_failed.store(true, Ordering::Relaxed);
                    }
                })
                .map_err(VulkanDecoderError::from)?;

            pending_outputs.push(PendingOutput::Frame(output_frame));
        }

        let mut ordered_frames = Vec::new();
        for event in pending_outputs {
            match event {
                PendingOutput::Frame(frame) => {
                    ordered_frames.extend(self.frame_sorter.put(frame));
                }
                PendingOutput::NonOutputFlush(flush_behavior) => {
                    ordered_frames.extend(
                        self.frame_sorter
                            .apply_flush_without_output(flush_behavior),
                    );
                }
            }
        }
        if flush {
            ordered_frames.append(&mut self.frame_sorter.flush());
        }

        for frame in ordered_frames {
            (self.on_frame_callback)(frame);
        }

        Ok(())
    }
}
