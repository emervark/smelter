use std::sync::Arc;

use super::{
    ParserErrorH265,
    bitstream::{BitReader, ceil_log2},
    common::{MAX_SHORT_TERM_RPS_PICS, ShortTermRefPicSet},
    nalu::NalUnitHeader,
    pps::Pps,
    sps::Sps,
};

/// HEVC slice coding type (ITU-T H.265 Table 7-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SliceType {
    /// B-slice (`slice_type == 0`).
    B = 0,
    /// P-slice (`slice_type == 1`).
    P = 1,
    /// I-slice (`slice_type == 2`).
    I = 2,
}

impl SliceType {
    fn from_raw(raw: u32) -> Result<Self, ParserErrorH265> {
        match raw {
            0 => Ok(Self::B),
            1 => Ok(Self::P),
            2 => Ok(Self::I),
            _ => Err(ParserErrorH265::OutOfRange {
                field: "slice_type",
                value: i64::from(raw),
                min: 0,
                max: 2,
            }),
        }
    }
}

/// Long-term reference picture entry signaled in a slice segment header
/// (ITU-T H.265 §7.3.6.1 & §7.4.7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SliceLongTermRefPic {
    /// Index into `sps.long_term_ref_pics` if signaled via the SPS table;
    /// `None` if signaled explicitly in the slice header.
    pub lt_idx_sps: Option<u8>,
    /// `PocLsbLt[i]`.
    pub poc_lsb_lt: u16,
    /// `UsedByCurrPicLt[i]`.
    pub used_by_curr_pic_lt_flag: bool,
    /// `delta_poc_msb_present_flag[i]`.
    pub delta_poc_msb_present_flag: bool,
    /// Raw `delta_poc_msb_cycle_lt[i]` (`0` when `!delta_poc_msb_present_flag`).
    pub delta_poc_msb_cycle_lt: u32,
    /// Accumulated `DeltaPocMsbCycleLt[i]` per ITU-T H.265 Equation (7-49).
    pub accumulated_delta_poc_msb_cycle_lt: u32,
}

/// Slice segment header fields present only in independent slice segments
/// (`!dependent_slice_segment_flag`), parsed up through
/// `slice_temporal_mvp_enabled_flag` (ITU-T H.265 §7.3.6.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndependentSliceHeader {
    pub slice_type: SliceType,
    pub pic_output_flag: bool,
    pub colour_plane_id: Option<u8>,
    pub slice_pic_order_cnt_lsb: u16,
    pub short_term_ref_pic_set_sps_flag: bool,
    /// Index into `sps.short_term_ref_pic_sets` when `short_term_ref_pic_set_sps_flag` is `true`.
    pub short_term_ref_pic_set_idx: Option<u8>,
    /// Active short-term RPS for this slice (`None` for IDR pictures).
    pub short_term_ref_pic_set: Option<ShortTermRefPicSet>,
    /// Exact number of RBSP bits consumed by the inline `st_ref_pic_set()` in the
    /// slice header (`0` for IDR pictures or when `short_term_ref_pic_set_sps_flag` is `true`).
    /// Emulation-prevention `0x03` bytes are excluded.
    pub num_bits_for_st_ref_pic_set_in_slice: u16,
    /// For an inline short-term RPS using inter-RPS prediction, `NumDeltaPocs[RefRpsIdx]`;
    /// `0` otherwise. Matches Vulkan's `StdVideoDecodeH265PictureInfo::NumDeltaPocsOfRefRpsIdx`.
    pub num_delta_pocs_of_ref_rps_idx: u8,
    pub num_long_term_sps: u8,
    pub num_long_term_pics: u8,
    pub long_term_ref_pics: Vec<SliceLongTermRefPic>,
    pub slice_temporal_mvp_enabled_flag: bool,
}

/// Parsed HEVC slice segment header (ITU-T H.265 §7.3.6.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SliceSegmentHeader {
    pub first_slice_segment_in_pic_flag: bool,
    pub no_output_of_prior_pics_flag: bool,
    pub slice_pic_parameter_set_id: u8,
    pub dependent_slice_segment_flag: bool,
    pub slice_segment_address: u32,
    /// Present when `!dependent_slice_segment_flag`. Dependent slice segments
    /// inherit these fields from the preceding independent slice segment.
    pub independent: Option<IndependentSliceHeader>,
}

impl SliceSegmentHeader {
    /// Parses a slice segment header from an extracted RBSP slice (starting
    /// immediately after the 2-byte HEVC NAL unit header).
    ///
    /// Parsing stops after `slice_temporal_mvp_enabled_flag`, which is sufficient
    /// to fill Vulkan's `StdVideoDecodeH265PictureInfo` and derive POC/RPS.
    pub(crate) fn parse<FPps, FSps>(
        nal_header: NalUnitHeader,
        rbsp: &[u8],
        get_pps: FPps,
        get_sps: FSps,
    ) -> Result<(Self, Arc<Pps>, Arc<Sps>), ParserErrorH265>
    where
        FPps: FnOnce(u8) -> Option<Arc<Pps>>,
        FSps: FnOnce(u8) -> Option<Arc<Sps>>,
    {
        let mut r = BitReader::new(rbsp);

        let first_slice_segment_in_pic_flag = r.read_bit()?;
        let no_output_of_prior_pics_flag = if nal_header.nal_unit_type.is_irap() {
            r.read_bit()?
        } else {
            false
        };

        let pps_id = r.read_ue()?;
        if pps_id > 63 {
            return Err(ParserErrorH265::OutOfRange {
                field: "slice_pic_parameter_set_id",
                value: i64::from(pps_id),
                min: 0,
                max: 63,
            });
        }
        let slice_pic_parameter_set_id = pps_id as u8;

        let pps = get_pps(slice_pic_parameter_set_id)
            .ok_or(ParserErrorH265::UnknownPps(slice_pic_parameter_set_id))?;
        let sps = get_sps(pps.pps_seq_parameter_set_id)
            .ok_or(ParserErrorH265::UnknownSps(pps.pps_seq_parameter_set_id))?;

        let mut dependent_slice_segment_flag = false;
        let mut slice_segment_address = 0u32;

        if !first_slice_segment_in_pic_flag {
            if pps.dependent_slice_segments_enabled_flag {
                dependent_slice_segment_flag = r.read_bit()?;
            }
            let pic_size_in_ctbs_y = sps.pic_size_in_ctbs_y();
            if pic_size_in_ctbs_y <= 1 {
                return Err(ParserErrorH265::InvalidSliceHeader(
                    "non-first slice segment in a single-CTB picture",
                ));
            }
            let addr_bits = sps.slice_segment_address_bits();
            slice_segment_address = r.read_bits(addr_bits)?;
            if slice_segment_address == 0 || slice_segment_address >= pic_size_in_ctbs_y {
                return Err(ParserErrorH265::OutOfRange {
                    field: "slice_segment_address",
                    value: i64::from(slice_segment_address),
                    min: 1,
                    max: i64::from(pic_size_in_ctbs_y - 1),
                });
            }
        }

        if dependent_slice_segment_flag {
            return Ok((
                Self {
                    first_slice_segment_in_pic_flag,
                    no_output_of_prior_pics_flag,
                    slice_pic_parameter_set_id,
                    dependent_slice_segment_flag,
                    slice_segment_address,
                    independent: None,
                },
                pps,
                sps,
            ));
        }

        // Skip slice_reserved_flag[0..pps.num_extra_slice_header_bits].
        if pps.num_extra_slice_header_bits > 0 {
            r.skip_bits(usize::from(pps.num_extra_slice_header_bits))?;
        }

        let slice_type = SliceType::from_raw(r.read_ue()?)?;
        let pic_output_flag = if pps.output_flag_present_flag {
            r.read_bit()?
        } else {
            true
        };

        let colour_plane_id = if sps.separate_colour_plane_flag {
            let id = r.read_bits(2)? as u8;
            if id > 2 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "colour_plane_id",
                    value: i64::from(id),
                    min: 0,
                    max: 2,
                });
            }
            Some(id)
        } else {
            None
        };

        let mut slice_pic_order_cnt_lsb = 0u16;
        let mut short_term_ref_pic_set_sps_flag = false;
        let mut short_term_ref_pic_set_idx = None;
        let mut short_term_ref_pic_set = None;
        let mut num_bits_for_st_ref_pic_set_in_slice = 0u16;
        let mut num_delta_pocs_of_ref_rps_idx = 0u8;
        let mut num_long_term_sps = 0u8;
        let mut num_long_term_pics = 0u8;
        let mut long_term_ref_pics = Vec::new();
        let mut slice_temporal_mvp_enabled_flag = false;

        if !nal_header.nal_unit_type.is_idr() {
            let poc_lsb_bits = sps.log2_max_pic_order_cnt_lsb_minus4 + 4;
            slice_pic_order_cnt_lsb = r.read_bits(poc_lsb_bits)? as u16;
            short_term_ref_pic_set_sps_flag = r.read_bit()?;

            let max_dpb_minus1 = sps
                .max_dec_pic_buffering_minus1_max()
                .min(MAX_SHORT_TERM_RPS_PICS);

            let active_st_rps = if !short_term_ref_pic_set_sps_flag {
                let num_sps_sets = sps.short_term_ref_pic_sets.len();
                let start_bit = r.bit_position();
                let inline_rps = ShortTermRefPicSet::parse(
                    &mut r,
                    num_sps_sets,
                    num_sps_sets,
                    &sps.short_term_ref_pic_sets,
                    max_dpb_minus1,
                )?;
                let end_bit = r.bit_position();
                num_bits_for_st_ref_pic_set_in_slice =
                    u16::try_from(end_bit - start_bit).map_err(|_| {
                        ParserErrorH265::InvalidSliceHeader(
                            "inline short-term RPS bit length exceeds u16::MAX",
                        )
                    })?;
                num_delta_pocs_of_ref_rps_idx = inline_rps.num_delta_pocs_of_ref_rps_idx;
                inline_rps
            } else {
                let num_sps_sets = sps.short_term_ref_pic_sets.len();
                if num_sps_sets == 0 {
                    return Err(ParserErrorH265::InvalidSliceHeader(
                        "short_term_ref_pic_set_sps_flag is 1 but SPS defines 0 short-term RPS",
                    ));
                }
                let idx = if num_sps_sets > 1 {
                    let bits = ceil_log2(num_sps_sets as u32);
                    let v = r.read_bits(bits)? as usize;
                    if v >= num_sps_sets {
                        return Err(ParserErrorH265::OutOfRange {
                            field: "short_term_ref_pic_set_idx",
                            value: v as i64,
                            min: 0,
                            max: (num_sps_sets - 1) as i64,
                        });
                    }
                    v
                } else {
                    0
                };
                short_term_ref_pic_set_idx = Some(idx as u8);
                sps.short_term_ref_pic_sets[idx].clone()
            };

            let st_count = usize::from(active_st_rps.num_delta_pocs());
            short_term_ref_pic_set = Some(active_st_rps);

            if sps.long_term_ref_pics_present_flag {
                let remaining_dpb_slots = max_dpb_minus1.saturating_sub(st_count);
                let sps_lt_count = sps.long_term_ref_pics.len();

                let lt_sps = if sps_lt_count > 0 {
                    let v = r.read_ue()? as usize;
                    let max_lt_sps = sps_lt_count.min(remaining_dpb_slots);
                    if v > max_lt_sps {
                        return Err(ParserErrorH265::OutOfRange {
                            field: "num_long_term_sps",
                            value: v as i64,
                            min: 0,
                            max: max_lt_sps as i64,
                        });
                    }
                    v
                } else {
                    0
                };

                let max_lt_pics = remaining_dpb_slots.saturating_sub(lt_sps);
                let lt_pics = r.read_ue()? as usize;
                if lt_pics > max_lt_pics {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "num_long_term_pics",
                        value: lt_pics as i64,
                        min: 0,
                        max: max_lt_pics as i64,
                    });
                }

                num_long_term_sps = lt_sps as u8;
                num_long_term_pics = lt_pics as u8;

                let total_lt = lt_sps + lt_pics;
                long_term_ref_pics.reserve(total_lt);
                let lt_idx_bits = ceil_log2(sps_lt_count as u32);
                let mut prev_cycle = 0u32;

                for i in 0..total_lt {
                    let (lt_idx_sps, poc_lsb_lt, used_by_curr_pic_lt_flag) = if i < lt_sps {
                        let idx = if sps_lt_count > 1 {
                            let v = r.read_bits(lt_idx_bits)? as usize;
                            if v >= sps_lt_count {
                                return Err(ParserErrorH265::OutOfRange {
                                    field: "lt_idx_sps",
                                    value: v as i64,
                                    min: 0,
                                    max: (sps_lt_count - 1) as i64,
                                });
                            }
                            v
                        } else {
                            0
                        };
                        let entry = sps.long_term_ref_pics[idx];
                        (Some(idx as u8), entry.poc_lsb, entry.used_by_curr_pic)
                    } else {
                        let lsb = r.read_bits(poc_lsb_bits)? as u16;
                        let used = r.read_bit()?;
                        (None, lsb, used)
                    };

                    let delta_poc_msb_present_flag = r.read_bit()?;
                    let delta_poc_msb_cycle_lt = if delta_poc_msb_present_flag {
                        r.read_ue()?
                    } else {
                        0
                    };

                    // Equation (7-49): resets at i == 0 and i == num_long_term_sps.
                    let accumulated = if i == 0 || i == lt_sps {
                        delta_poc_msb_cycle_lt
                    } else {
                        delta_poc_msb_cycle_lt.checked_add(prev_cycle).ok_or(
                            ParserErrorH265::InvalidSliceHeader("DeltaPocMsbCycleLt overflow"),
                        )?
                    };
                    prev_cycle = accumulated;

                    long_term_ref_pics.push(SliceLongTermRefPic {
                        lt_idx_sps,
                        poc_lsb_lt,
                        used_by_curr_pic_lt_flag,
                        delta_poc_msb_present_flag,
                        delta_poc_msb_cycle_lt,
                        accumulated_delta_poc_msb_cycle_lt: accumulated,
                    });
                }
            }

            if sps.sps_temporal_mvp_enabled_flag {
                slice_temporal_mvp_enabled_flag = r.read_bit()?;
            }
        }

        let independent = IndependentSliceHeader {
            slice_type,
            pic_output_flag,
            colour_plane_id,
            slice_pic_order_cnt_lsb,
            short_term_ref_pic_set_sps_flag,
            short_term_ref_pic_set_idx,
            short_term_ref_pic_set,
            num_bits_for_st_ref_pic_set_in_slice,
            num_delta_pocs_of_ref_rps_idx,
            num_long_term_sps,
            num_long_term_pics,
            long_term_ref_pics,
            slice_temporal_mvp_enabled_flag,
        };

        Ok((
            Self {
                first_slice_segment_in_pic_flag,
                no_output_of_prior_pics_flag,
                slice_pic_parameter_set_id,
                dependent_slice_segment_flag,
                slice_segment_address,
                independent: Some(independent),
            },
            pps,
            sps,
        ))
    }
}

/// Parsed HEVC slice segment bundled with its active SPS and PPS.
#[derive(Debug, Clone)]
pub(crate) struct SliceSegment {
    pub nal_header: NalUnitHeader,
    pub header: SliceSegmentHeader,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
}
