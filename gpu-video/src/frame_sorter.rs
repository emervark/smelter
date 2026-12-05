use std::collections::BinaryHeap;

use crate::{
    FrameMetadata, OutputFrame, PixelFormat,
    device::{ColorRange, ColorSpace},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum FrameFlushBehavior {
    /// Normal picture: push into the reorder heap and emit while `len > max_num_reorder_frames`.
    #[default]
    None,
    /// Flush all prior buffered frames in POC order, then emit this frame immediately
    /// (H.264 IDR, H.265 `IDR_N_LP` / `BLA_N_LP`).
    FlushAndEmitImmediately,
    /// Flush all prior buffered frames in POC order, then push this frame into the reorder heap
    /// so subsequent RADL leading pictures with smaller POC can precede it
    /// (H.265 `IDR_W_RADL`, `BLA_W_RADL`, `BLA_W_LP`, `CRA` with `NoRaslOutputFlag == 1`).
    FlushBeforePush,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DecodeResultMetadata {
    pub(crate) pts: Option<u64>,
    pub(crate) pic_order_cnt: i32,
    pub(crate) max_num_reorder_frames: u64,
    pub(crate) flush_behavior: FrameFlushBehavior,
    pub(crate) color_space: ColorSpace,
    pub(crate) color_range: ColorRange,
    pub(crate) pixel_format: PixelFormat,
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) cropped_width: u32,
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) cropped_height: u32,
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) crop_offset_x: u32,
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) crop_offset_y: u32,
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) output_frame: bool,
}

pub(crate) struct DecodeResult<T> {
    pub(crate) frame: T,
    pub(crate) metadata: DecodeResultMetadata,
}

impl<T> PartialEq for DecodeResult<T> {
    fn eq(&self, other: &Self) -> bool {
        self.metadata
            .pic_order_cnt
            .eq(&other.metadata.pic_order_cnt)
    }
}

impl<T> Eq for DecodeResult<T> {}

impl<T> PartialOrd for DecodeResult<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for DecodeResult<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.metadata
            .pic_order_cnt
            .cmp(&other.metadata.pic_order_cnt)
            .reverse()
    }
}

impl<T> From<DecodeResult<T>> for OutputFrame<T> {
    fn from(result: DecodeResult<T>) -> Self {
        Self {
            data: result.frame,
            metadata: FrameMetadata {
                pts: result.metadata.pts,
                color_space: result.metadata.color_space,
                color_range: result.metadata.color_range,
                bit_depth: result.metadata.pixel_format.bit_depth(),
            },
        }
    }
}

pub(crate) struct FrameSorter<T> {
    frames: BinaryHeap<DecodeResult<T>>,
}

impl<T> Default for FrameSorter<T> {
    fn default() -> Self {
        Self {
            frames: Default::default(),
        }
    }
}

impl<T> FrameSorter<T> {
    pub(crate) fn put(&mut self, frame: DecodeResult<T>) -> Vec<OutputFrame<T>> {
        let max_num_reorder_frames = frame.metadata.max_num_reorder_frames as usize;
        let flush_behavior = frame.metadata.flush_behavior;
        let mut result = Vec::new();

        match flush_behavior {
            FrameFlushBehavior::FlushAndEmitImmediately => {
                while let Some(prior) = self.frames.pop() {
                    result.push(prior.into());
                }

                result.push(frame.into());
            }
            FrameFlushBehavior::FlushBeforePush => {
                while let Some(prior) = self.frames.pop() {
                    result.push(prior.into());
                }

                self.frames.push(frame);

                while self.frames.len() > max_num_reorder_frames {
                    if let Some(next) = self.frames.pop() {
                        result.push(next.into());
                    }
                }
            }
            FrameFlushBehavior::None => {
                self.frames.push(frame);

                while self.frames.len() > max_num_reorder_frames {
                    if let Some(next) = self.frames.pop() {
                        result.push(next.into());
                    }
                }
            }
        }

        result
    }

    #[cfg_attr(any(not(feature = "wgpu"), video_toolbox), expect(dead_code))]
    pub(crate) fn put_frames(&mut self, frames: Vec<DecodeResult<T>>) -> Vec<OutputFrame<T>> {
        let mut result = Vec::new();
        for unsorted_frame in frames {
            let mut sorted_frames = self.put(unsorted_frame);
            result.append(&mut sorted_frames);
        }

        result
    }

    pub(crate) fn flush(&mut self) -> Vec<OutputFrame<T>> {
        let mut result = Vec::with_capacity(self.frames.len());

        while !self.frames.is_empty() {
            let frame = self.frames.pop().unwrap();
            result.push(frame.into());
        }

        result
    }
}
