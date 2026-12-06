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
    /// Discard all prior buffered frames without emitting them, then emit this frame immediately
    /// (H.265 `IDR_N_LP` / `BLA_N_LP` with `no_output_of_prior_pics_flag == 1`).
    #[cfg_attr(video_toolbox, expect(dead_code))]
    DiscardAndEmitImmediately,
    /// Discard all prior buffered frames without emitting them, then push this frame into the
    /// reorder heap so subsequent RADL leading pictures can precede it
    /// (H.265 `IDR_W_RADL`, `BLA_W_RADL`, `BLA_W_LP`, `CRA` with `NoRaslOutputFlag == 1` and
    /// `no_output_of_prior_pics_flag == 1`).
    #[cfg_attr(video_toolbox, expect(dead_code))]
    DiscardBeforePush,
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
    fn emit_excess(&mut self, max_num_reorder_frames: usize, result: &mut Vec<OutputFrame<T>>) {
        while self.frames.len() > max_num_reorder_frames {
            if let Some(next) = self.frames.pop() {
                result.push(next.into());
            }
        }
    }

    pub(crate) fn put(&mut self, frame: DecodeResult<T>) -> Vec<OutputFrame<T>> {
        let max_num_reorder_frames = frame.metadata.max_num_reorder_frames as usize;
        let flush_behavior = frame.metadata.flush_behavior;
        let mut result = Vec::new();

        match flush_behavior {
            FrameFlushBehavior::FlushAndEmitImmediately => {
                result.extend(self.flush());
                result.push(frame.into());
            }
            FrameFlushBehavior::FlushBeforePush => {
                result.extend(self.flush());
                self.frames.push(frame);
                self.emit_excess(max_num_reorder_frames, &mut result);
            }
            FrameFlushBehavior::DiscardAndEmitImmediately => {
                self.discard();
                result.push(frame.into());
            }
            FrameFlushBehavior::DiscardBeforePush => {
                self.discard();
                self.frames.push(frame);
                self.emit_excess(max_num_reorder_frames, &mut result);
            }
            FrameFlushBehavior::None => {
                self.frames.push(frame);
                self.emit_excess(max_num_reorder_frames, &mut result);
            }
        }

        result
    }

    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) fn apply_flush_without_output(
        &mut self,
        flush_behavior: FrameFlushBehavior,
    ) -> Vec<OutputFrame<T>> {
        match flush_behavior {
            FrameFlushBehavior::None => Vec::new(),
            FrameFlushBehavior::FlushAndEmitImmediately | FrameFlushBehavior::FlushBeforePush => {
                self.flush()
            }
            FrameFlushBehavior::DiscardAndEmitImmediately
            | FrameFlushBehavior::DiscardBeforePush => {
                self.discard();
                Vec::new()
            }
        }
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

        while let Some(frame) = self.frames.pop() {
            result.push(frame.into());
        }

        result
    }

    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) fn discard(&mut self) {
        self.frames.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(poc: i32, flush_behavior: FrameFlushBehavior, output_frame: bool) -> DecodeResultMetadata {
        DecodeResultMetadata {
            pts: None,
            pic_order_cnt: poc,
            max_num_reorder_frames: 2,
            flush_behavior,
            color_space: ColorSpace::BT709,
            color_range: ColorRange::Limited,
            pixel_format: PixelFormat::Nv12,
            cropped_width: 352,
            cropped_height: 288,
            crop_offset_x: 0,
            crop_offset_y: 0,
            output_frame,
        }
    }

    #[test]
    fn discard_and_non_output_flush_behaviors() {
        // Non-output resetting IRAP with FlushBeforePush flushes prior buffered frames.
        let mut sorter = FrameSorter::<i32>::default();
        assert!(
            sorter
                .put(DecodeResult {
                    frame: 10,
                    metadata: meta(10, FrameFlushBehavior::None, true),
                })
                .is_empty()
        );
        assert!(
            sorter
                .put(DecodeResult {
                    frame: 8,
                    metadata: meta(8, FrameFlushBehavior::None, true),
                })
                .is_empty()
        );
        let flushed: Vec<i32> = sorter
            .apply_flush_without_output(FrameFlushBehavior::FlushBeforePush)
            .into_iter()
            .map(|f| f.data)
            .collect();
        assert_eq!(flushed, vec![8, 10]);
        assert!(sorter.flush().is_empty());

        // Non-output resetting IRAP with DiscardBeforePush discards prior buffered frames.
        sorter.put(DecodeResult {
            frame: 20,
            metadata: meta(20, FrameFlushBehavior::None, true),
        });
        sorter.put(DecodeResult {
            frame: 18,
            metadata: meta(18, FrameFlushBehavior::None, true),
        });
        assert!(
            sorter
                .apply_flush_without_output(FrameFlushBehavior::DiscardBeforePush)
                .is_empty()
        );
        assert!(sorter.flush().is_empty());

        // Output IRAP with DiscardAndEmitImmediately discards prior frames and emits itself.
        sorter.put(DecodeResult {
            frame: 30,
            metadata: meta(30, FrameFlushBehavior::None, true),
        });
        let emitted: Vec<i32> = sorter
            .put(DecodeResult {
                frame: 0,
                metadata: meta(0, FrameFlushBehavior::DiscardAndEmitImmediately, true),
            })
            .into_iter()
            .map(|f| f.data)
            .collect();
        assert_eq!(emitted, vec![0]);
        assert!(sorter.flush().is_empty());

        // Output IRAP with DiscardBeforePush discards prior frames and lets RADL frames sort first.
        sorter.put(DecodeResult {
            frame: 40,
            metadata: meta(40, FrameFlushBehavior::None, true),
        });
        assert!(
            sorter
                .put(DecodeResult {
                    frame: 0,
                    metadata: meta(0, FrameFlushBehavior::DiscardBeforePush, true),
                })
                .is_empty()
        );
        assert!(
            sorter
                .put(DecodeResult {
                    frame: -1,
                    metadata: meta(-1, FrameFlushBehavior::None, true),
                })
                .is_empty()
        );
        let remaining: Vec<i32> = sorter.flush().into_iter().map(|f| f.data).collect();
        assert_eq!(remaining, vec![-1, 0]);
    }
}
