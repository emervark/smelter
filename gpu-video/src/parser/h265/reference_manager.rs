use std::sync::Arc;

use rustc_hash::FxHashSet;

use crate::{
    device::CorruptedStateHandling,
    frame_sorter::FrameFlushBehavior,
    parser::{
        h265::{
            au_splitter::{AccessUnitH265, ParsedNaluH265},
            nalu::NalUnitType,
            poc_rps::{LongTermPoc, PocRpsTracker},
            pps::Pps,
            sps::Sps,
            vps::Vps,
        },
        reference_manager::{ReferenceId, ReferenceManagementError},
    },
};

/// Maximum number of entries in `StdVideoDecodeH265PictureInfo::{RefPicSetStCurrBefore, RefPicSetStCurrAfter, RefPicSetLtCurr}`.
pub(crate) const MAX_REF_PIC_SET_LIST_SIZE: usize = 8;

/// Reference picture metadata for a retained DPB entry during HEVC picture decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReferencePictureInfoH265 {
    pub(crate) id: ReferenceId,
    pub(crate) pic_order_cnt_val: i32,
    pub(crate) used_for_long_term_reference: bool,
}

/// Complete per-picture metadata required by the Vulkan Video H.265 decoder.
#[derive(Debug, Clone)]
pub(crate) struct DecodeInformationH265 {
    /// Concatenated slice segment NAL units, each prefixed with the 3-byte Annex B
    /// `start_code_prefix_one_3bytes` (`0x000001`) as required by `VK_KHR_video_decode_h265`.
    pub(crate) bitstream: Vec<u8>,
    /// Byte offset of each slice segment's `0x000001` start code in `bitstream`.
    pub(crate) slice_segment_offsets: Vec<u32>,
    pub(crate) vps_id: u8,
    pub(crate) sps_id: u8,
    pub(crate) pps_id: u8,
    pub(crate) pic_order_cnt_val: i32,
    pub(crate) is_irap: bool,
    pub(crate) is_idr: bool,
    pub(crate) is_reference: bool,
    pub(crate) short_term_ref_pic_set_sps_flag: bool,
    pub(crate) num_bits_for_st_ref_pic_set_in_slice: u16,
    pub(crate) num_delta_pocs_of_ref_rps_idx: u8,
    /// `RefPicSetStCurrBefore` entries (`None` when missing in tolerant mode).
    pub(crate) ref_pic_set_st_curr_before: Vec<Option<ReferenceId>>,
    /// `RefPicSetStCurrAfter` entries (`None` when missing in tolerant mode).
    pub(crate) ref_pic_set_st_curr_after: Vec<Option<ReferenceId>>,
    /// `RefPicSetLtCurr` entries (`None` when missing in tolerant mode).
    pub(crate) ref_pic_set_lt_curr: Vec<Option<ReferenceId>>,
    /// All retained active references (`StCurrBefore` ∪ `StCurrAfter` ∪ `StFoll` ∪ `LtCurr` ∪ `LtFoll`),
    /// deduplicated by [`ReferenceId`], passed in `VkVideoDecodeInfoKHR::pReferenceSlots`.
    pub(crate) reference_pictures: Vec<ReferencePictureInfoH265>,
    pub(crate) pts: Option<u64>,
    pub(crate) max_num_reorder_frames: u64,
    pub(crate) flush_behavior: FrameFlushBehavior,
    pub(crate) pic_output_flag: bool,
    /// `true` for IRAP pictures with `NoRaslOutputFlag == 1` whose slice header sets
    /// `no_output_of_prior_pics_flag == 1`, instructing the backend to discard buffered
    /// prior output frames instead of flushing them.
    pub(crate) no_output_of_prior_pics: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum DecoderInstructionH265 {
    Vps(Arc<Vps>),
    Sps(Arc<Sps>),
    Pps(Arc<Pps>),
    Drop {
        reference_ids: Vec<ReferenceId>,
    },
    Decode {
        decode_info: Box<DecodeInformationH265>,
        reference_id: ReferenceId,
        /// `true` for IRAP pictures with `NoRaslOutputFlag == 1` (IDR, BLA, first/post-EOS CRA),
        /// instructing the backend to check session recreation, clear all prior DPB slots, and
        /// issue `VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR`.
        reset_session: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct RetainedReference {
    id: ReferenceId,
    pic_order_cnt_val: i32,
    is_long_term: bool,
}

/// Stateful HEVC DPB / RPS reference manager converting [`AccessUnitH265`]s into
/// [`DecoderInstructionH265`]s.
#[derive(Debug)]
pub(crate) struct ReferenceContextH265 {
    poc_rps: PocRpsTracker,
    retained_references: Vec<RetainedReference>,
    next_reference_id: usize,
    detected_corrupted_state: bool,
    corrupted_state_handling: CorruptedStateHandling,
    active_bit_depth: Option<(u8, u8)>,
}

impl ReferenceContextH265 {
    pub(crate) fn new(corrupted_state_handling: CorruptedStateHandling) -> Self {
        Self {
            poc_rps: PocRpsTracker::new(),
            retained_references: Vec::new(),
            next_reference_id: 0,
            detected_corrupted_state: false,
            corrupted_state_handling,
            active_bit_depth: None,
        }
    }

    pub(crate) fn mark_corrupted_state(&mut self) {
        self.detected_corrupted_state = true;
    }

    fn next_reference_id(&mut self) -> ReferenceId {
        let id = ReferenceId(self.next_reference_id);
        self.next_reference_id += 1;
        id
    }

    fn find_short_term(
        &self,
        poc: i32,
        marked_long_term: &FxHashSet<ReferenceId>,
    ) -> Option<RetainedReference> {
        self.retained_references.iter().copied().find(|r| {
            !r.is_long_term && !marked_long_term.contains(&r.id) && r.pic_order_cnt_val == poc
        })
    }

    fn find_long_term(&self, lt: LongTermPoc, max_poc_lsb: i32) -> Option<RetainedReference> {
        let lsb_mask = max_poc_lsb - 1;
        self.retained_references.iter().copied().find(|r| {
            if lt.delta_poc_msb_present {
                r.pic_order_cnt_val == lt.poc
            } else {
                (r.pic_order_cnt_val & lsb_mask) == lt.poc
            }
        })
    }

    pub(crate) fn put_access_unit(
        &mut self,
        au: AccessUnitH265,
    ) -> Result<Vec<DecoderInstructionH265>, ReferenceManagementError> {
        let mut instructions = Vec::new();
        let mut saw_slice = false;
        let mut leading_eos = false;
        let mut trailing_eos = false;

        for nalu in &au.nalus {
            match &nalu.parsed {
                ParsedNaluH265::Vps(vps) => {
                    instructions.push(DecoderInstructionH265::Vps(Arc::clone(vps)));
                }
                ParsedNaluH265::Sps(sps) => {
                    instructions.push(DecoderInstructionH265::Sps(Arc::clone(sps)));
                }
                ParsedNaluH265::Pps(pps) => {
                    instructions.push(DecoderInstructionH265::Pps(Arc::clone(pps)));
                }
                ParsedNaluH265::Slice(_) => {
                    saw_slice = true;
                }
                ParsedNaluH265::Other(NalUnitType::Eos | NalUnitType::Eob)
                    if nalu.header.nuh_layer_id == 0 =>
                {
                    if saw_slice {
                        trailing_eos = true;
                    } else {
                        leading_eos = true;
                    }
                }
                ParsedNaluH265::Other(_) => {}
            }
        }

        if leading_eos {
            self.poc_rps.notify_eos();
        }

        let Some(first_slice) = au.first_slice() else {
            if trailing_eos {
                self.poc_rps.notify_eos();
            }
            return Ok(instructions);
        };

        let Some(indep) = &first_slice.header.independent else {
            return Err(ReferenceManagementError::IncorrectData(
                "first slice segment in HEVC access unit is a dependent slice segment".into(),
            ));
        };

        let nal_type = first_slice.nal_header.nal_unit_type;
        let sps = &first_slice.sps;
        let pps = &first_slice.pps;
        let pic_bit_depth = (sps.bit_depth_luma(), sps.bit_depth_chroma());

        // Switching bit depth at any IRAP (including a CRA without an intervening EOS NAL unit)
        // starts a new CVS with incompatible DPB image format and cannot reference prior pictures.
        if nal_type.is_irap()
            && self
                .active_bit_depth
                .is_some_and(|prev| prev != pic_bit_depth)
        {
            self.poc_rps.notify_eos();
        }

        // When recovering from corrupted state, treat the next IRAP (including CRA) as having
        // NoRaslOutputFlag = 1 so stale/broken references are dropped and un-decodable RASL
        // pictures are skipped (ITU-T H.265 §8.1.3).
        if self.detected_corrupted_state {
            if nal_type.is_irap() {
                self.poc_rps.notify_eos();
            } else if self.corrupted_state_handling == CorruptedStateHandling::Strict {
                if trailing_eos {
                    self.poc_rps.notify_eos();
                }
                return Err(ReferenceManagementError::CorruptedState);
            }
        }

        // Build the Vulkan H.265 slice bitstream where every slice segment at
        // `slice_segment_offsets[i]` starts with the 3-byte Annex B start code `0x000001`
        // (`start_code_prefix_one_3bytes`, ITU-T H.265 Annex B.2 / VK_KHR_video_decode_h265).
        let mut bitstream = Vec::new();
        let mut slice_segment_offsets = Vec::new();
        for (_, raw_bytes, _) in au.slices() {
            let nal_payload = if let Some(rest) = raw_bytes.strip_prefix(&[0, 0, 0, 1]) {
                rest
            } else if let Some(rest) = raw_bytes.strip_prefix(&[0, 0, 1]) {
                rest
            } else {
                raw_bytes
            };
            if nal_payload.is_empty() {
                continue;
            }
            slice_segment_offsets.push(bitstream.len() as u32);
            bitstream.extend_from_slice(&[0x00, 0x00, 0x01]);
            bitstream.extend_from_slice(nal_payload);
        }
        if bitstream.is_empty() || slice_segment_offsets.is_empty() {
            return Err(ReferenceManagementError::IncorrectData(
                "HEVC access unit contains no slice segment bytes".into(),
            ));
        }

        let pts = au.slices().last().and_then(|(_, _, pts)| pts);

        let pic_order = self.poc_rps.process_slice(first_slice).map_err(|err| {
            ReferenceManagementError::IncorrectData(format!("POC/RPS derivation failed: {err}"))
        })?;

        if trailing_eos {
            self.poc_rps.notify_eos();
        }

        // ITU-T H.265 §8.1.3: skip RASL pictures whose associated IRAP had NoRaslOutputFlag == 1
        // without touching the DPB or outputting a frame.
        if pic_order.skip_rasl {
            return Ok(instructions);
        }

        self.active_bit_depth = Some(pic_bit_depth);

        let is_reference = pic_order.is_reference;

        let max_sub_layer = usize::from(sps.sps_max_sub_layers_minus1);
        let max_num_reorder_frames =
            u64::from(sps.sub_layer_ordering_info.max_num_reorder_pics[max_sub_layer]);

        let reset_session = pic_order.is_irap && pic_order.no_rasl_output_flag;

        if reset_session {
            self.detected_corrupted_state = false;
            self.retained_references.clear();

            let flush_behavior = match nal_type {
                NalUnitType::IdrNLp | NalUnitType::BlaNLp => {
                    FrameFlushBehavior::FlushAndEmitImmediately
                }
                _ => FrameFlushBehavior::FlushBeforePush,
            };

            let reference_id = self.next_reference_id();
            if is_reference {
                self.retained_references.push(RetainedReference {
                    id: reference_id,
                    pic_order_cnt_val: pic_order.pic_order_cnt_val,
                    is_long_term: false,
                });
            }

            let decode_info = Box::new(DecodeInformationH265 {
                bitstream,
                slice_segment_offsets,
                vps_id: sps.sps_video_parameter_set_id,
                sps_id: pps.pps_seq_parameter_set_id,
                pps_id: pps.pps_pic_parameter_set_id,
                pic_order_cnt_val: pic_order.pic_order_cnt_val,
                is_irap: pic_order.is_irap,
                is_idr: pic_order.is_idr,
                is_reference,
                short_term_ref_pic_set_sps_flag: indep.short_term_ref_pic_set_sps_flag,
                num_bits_for_st_ref_pic_set_in_slice: indep.num_bits_for_st_ref_pic_set_in_slice,
                num_delta_pocs_of_ref_rps_idx: indep.num_delta_pocs_of_ref_rps_idx,
                ref_pic_set_st_curr_before: Vec::new(),
                ref_pic_set_st_curr_after: Vec::new(),
                ref_pic_set_lt_curr: Vec::new(),
                reference_pictures: Vec::new(),
                pts,
                max_num_reorder_frames,
                flush_behavior,
                pic_output_flag: indep.pic_output_flag,
                no_output_of_prior_pics: first_slice.header.no_output_of_prior_pics_flag,
            });

            instructions.push(DecoderInstructionH265::Decode {
                decode_info,
                reference_id,
                reset_session: true,
            });
            if !is_reference {
                instructions.push(DecoderInstructionH265::Drop {
                    reference_ids: vec![reference_id],
                });
            }

            return Ok(instructions);
        }

        // Validate RPS list lengths against Vulkan's fixed-size [u8; 8] arrays before mutating state.
        if pic_order.rps.poc_st_curr_before.len() > MAX_REF_PIC_SET_LIST_SIZE {
            return Err(ReferenceManagementError::IncorrectData(format!(
                "RefPicSetStCurrBefore has {} entries, exceeding Vulkan limit {MAX_REF_PIC_SET_LIST_SIZE}",
                pic_order.rps.poc_st_curr_before.len()
            )));
        }
        if pic_order.rps.poc_st_curr_after.len() > MAX_REF_PIC_SET_LIST_SIZE {
            return Err(ReferenceManagementError::IncorrectData(format!(
                "RefPicSetStCurrAfter has {} entries, exceeding Vulkan limit {MAX_REF_PIC_SET_LIST_SIZE}",
                pic_order.rps.poc_st_curr_after.len()
            )));
        }
        if pic_order.rps.poc_lt_curr.len() > MAX_REF_PIC_SET_LIST_SIZE {
            return Err(ReferenceManagementError::IncorrectData(format!(
                "RefPicSetLtCurr has {} entries, exceeding Vulkan limit {MAX_REF_PIC_SET_LIST_SIZE}",
                pic_order.rps.poc_lt_curr.len()
            )));
        }

        // ITU-T H.265 §8.3.2: resolve LtCurr and LtFoll first and mark every matched picture
        // as "used for long-term reference", then resolve StCurrBefore, StCurrAfter, and StFoll
        // only against pictures that are still marked "used for short-term reference".
        let max_poc_lsb = sps.max_pic_order_cnt_lsb();
        let mut retained_ids = FxHashSet::default();
        let mut marked_long_term = FxHashSet::default();
        let mut reference_pictures = Vec::new();
        let mut push_ref = |entry: RetainedReference, is_long_term: bool| {
            if retained_ids.insert(entry.id) {
                reference_pictures.push(ReferencePictureInfoH265 {
                    id: entry.id,
                    pic_order_cnt_val: entry.pic_order_cnt_val,
                    used_for_long_term_reference: is_long_term,
                });
            }
        };

        let mut ref_pic_set_lt_curr = Vec::with_capacity(pic_order.rps.poc_lt_curr.len());
        for &lt in &pic_order.rps.poc_lt_curr {
            match self.find_long_term(lt, max_poc_lsb) {
                Some(entry) => {
                    marked_long_term.insert(entry.id);
                    push_ref(entry, true);
                    ref_pic_set_lt_curr.push(Some(entry.id));
                }
                None => {
                    if self.corrupted_state_handling == CorruptedStateHandling::Strict {
                        self.detected_corrupted_state = true;
                        return Err(ReferenceManagementError::CorruptedState);
                    }
                    tracing::debug!(?lt, "Missing long-term LtCurr reference in tolerant mode");
                    ref_pic_set_lt_curr.push(None);
                }
            }
        }

        for &lt in &pic_order.rps.poc_lt_foll {
            if let Some(entry) = self.find_long_term(lt, max_poc_lsb) {
                marked_long_term.insert(entry.id);
                push_ref(entry, true);
            }
        }

        let mut ref_pic_set_st_curr_before =
            Vec::with_capacity(pic_order.rps.poc_st_curr_before.len());
        for &poc in &pic_order.rps.poc_st_curr_before {
            match self.find_short_term(poc, &marked_long_term) {
                Some(entry) => {
                    push_ref(entry, false);
                    ref_pic_set_st_curr_before.push(Some(entry.id));
                }
                None => {
                    if self.corrupted_state_handling == CorruptedStateHandling::Strict {
                        self.detected_corrupted_state = true;
                        return Err(ReferenceManagementError::CorruptedState);
                    }
                    tracing::debug!(
                        poc,
                        "Missing short-term StCurrBefore reference in tolerant mode"
                    );
                    ref_pic_set_st_curr_before.push(None);
                }
            }
        }

        let mut ref_pic_set_st_curr_after =
            Vec::with_capacity(pic_order.rps.poc_st_curr_after.len());
        for &poc in &pic_order.rps.poc_st_curr_after {
            match self.find_short_term(poc, &marked_long_term) {
                Some(entry) => {
                    push_ref(entry, false);
                    ref_pic_set_st_curr_after.push(Some(entry.id));
                }
                None => {
                    if self.corrupted_state_handling == CorruptedStateHandling::Strict {
                        self.detected_corrupted_state = true;
                        return Err(ReferenceManagementError::CorruptedState);
                    }
                    tracing::debug!(
                        poc,
                        "Missing short-term StCurrAfter reference in tolerant mode"
                    );
                    ref_pic_set_st_curr_after.push(None);
                }
            }
        }

        for &poc in &pic_order.rps.poc_st_foll {
            if let Some(entry) = self.find_short_term(poc, &marked_long_term) {
                push_ref(entry, false);
            }
        }

        // ITU-T H.265 §8.3.2: mark pictures matched by LtCurr / LtFoll as long-term, and
        // mark every picture in the DPB not present in any of the five RPS lists as
        // "unused for reference" BEFORE decoding the current picture, freeing its DPB slot.
        let mut dropped_ids = Vec::new();
        self.retained_references.retain_mut(|entry| {
            if retained_ids.contains(&entry.id) {
                if marked_long_term.contains(&entry.id) {
                    entry.is_long_term = true;
                }
                true
            } else {
                dropped_ids.push(entry.id);
                false
            }
        });

        if !dropped_ids.is_empty() {
            instructions.push(DecoderInstructionH265::Drop {
                reference_ids: dropped_ids,
            });
        }

        let reference_id = self.next_reference_id();
        if is_reference {
            self.retained_references.push(RetainedReference {
                id: reference_id,
                pic_order_cnt_val: pic_order.pic_order_cnt_val,
                is_long_term: false,
            });
        }

        let decode_info = Box::new(DecodeInformationH265 {
            bitstream,
            slice_segment_offsets,
            vps_id: sps.sps_video_parameter_set_id,
            sps_id: pps.pps_seq_parameter_set_id,
            pps_id: pps.pps_pic_parameter_set_id,
            pic_order_cnt_val: pic_order.pic_order_cnt_val,
            is_irap: pic_order.is_irap,
            is_idr: pic_order.is_idr,
            is_reference,
            short_term_ref_pic_set_sps_flag: indep.short_term_ref_pic_set_sps_flag,
            num_bits_for_st_ref_pic_set_in_slice: indep.num_bits_for_st_ref_pic_set_in_slice,
            num_delta_pocs_of_ref_rps_idx: indep.num_delta_pocs_of_ref_rps_idx,
            ref_pic_set_st_curr_before,
            ref_pic_set_st_curr_after,
            ref_pic_set_lt_curr,
            reference_pictures,
            pts,
            max_num_reorder_frames,
            flush_behavior: FrameFlushBehavior::None,
            pic_output_flag: indep.pic_output_flag,
            no_output_of_prior_pics: false,
        });

        instructions.push(DecoderInstructionH265::Decode {
            decode_info,
            reference_id,
            reset_session: false,
        });
        if !is_reference {
            instructions.push(DecoderInstructionH265::Drop {
                reference_ids: vec![reference_id],
            });
        }

        Ok(instructions)
    }
}

pub(crate) fn compile_to_decoder_instructions_h265(
    reference_ctx: &mut ReferenceContextH265,
    access_units: Vec<AccessUnitH265>,
) -> Result<Vec<DecoderInstructionH265>, ReferenceManagementError> {
    let mut instructions = Vec::new();
    for au in access_units {
        instructions.extend(reference_ctx.put_access_unit(au)?);
    }
    Ok(instructions)
}
