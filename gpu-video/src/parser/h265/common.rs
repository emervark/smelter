use super::{ParserErrorH265, bitstream::BitReader};

/// Maximum number of temporal sub-layers in HEVC (`max_sub_layers_minus1 <= 6`).
pub(crate) const MAX_SUB_LAYERS: usize = 7;

/// Maximum DPB size in HEVC (`MaxDpbSize <= 16`, so `max_dec_pic_buffering_minus1 <= 15`).
pub(crate) const MAX_DEC_PIC_BUFFERING_MINUS1: u32 = 15;

/// Maximum number of short-term reference picture sets in an SPS (ITU-T H.265 §7.4.3.2.1).
pub(crate) const MAX_SHORT_TERM_REF_PIC_SETS: usize = 64;

/// Maximum number of long-term reference pictures in an SPS (ITU-T H.265 §7.4.3.2.1).
pub(crate) const MAX_LONG_TERM_REF_PIC_SETS_SPS: usize = 32;

/// Maximum number of pictures in a single short-term RPS (`MaxDpbSize - 1 = 15`).
pub(crate) const MAX_SHORT_TERM_RPS_PICS: usize = 15;

/// Maximum value of `abs_delta_rps_minus1`, `delta_poc_s0_minus1`, and
/// `delta_poc_s1_minus1` (ITU-T H.265 §7.4.8: `2^15 - 1`).
pub(crate) const MAX_DELTA_POC_MINUS1: u32 = 32_767;

/// Maximum `cpb_cnt_minus1[i]` in HRD parameters (ITU-T H.265 §E.3.2).
const MAX_CPB_CNT_MINUS1: u32 = 31;

/// Default 4x4 scaling list (ITU-T H.265 Table 7-5).
pub(crate) const DEFAULT_SCALING_LIST_4X4: [u8; 16] = [16; 16];

/// Default 8x8/16x16/32x32 Intra scaling list in up-right diagonal scan order
/// (ITU-T H.265 Table 7-6).
pub(crate) const DEFAULT_SCALING_LIST_8X8_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, //
    17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24, //
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, //
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];

/// Default 8x8/16x16/32x32 Inter scaling list in up-right diagonal scan order
/// (ITU-T H.265 Table 7-6).
pub(crate) const DEFAULT_SCALING_LIST_8X8_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, //
    18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, //
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, //
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

/// Per-sub-layer profile and level overrides inside `profile_tier_level()`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SubLayerProfileTierLevel {
    pub profile_present_flag: bool,
    pub level_present_flag: bool,
    pub profile_space: u8,
    pub tier_flag: bool,
    pub profile_idc: u8,
    pub profile_compatibility_flags: u32,
    pub progressive_source_flag: bool,
    pub interlaced_source_flag: bool,
    pub non_packed_constraint_flag: bool,
    pub frame_only_constraint_flag: bool,
    pub level_idc: u8,
}

/// HEVC `profile_tier_level()` syntax structure (ITU-T H.265 §7.3.3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: bool,
    pub general_profile_idc: u8,
    /// Bit `31 - j` corresponds to `general_profile_compatibility_flag[j]`.
    pub general_profile_compatibility_flags: u32,
    pub general_progressive_source_flag: bool,
    pub general_interlaced_source_flag: bool,
    pub general_non_packed_constraint_flag: bool,
    pub general_frame_only_constraint_flag: bool,
    /// Remaining 44 constraint/reserved bits after `general_frame_only_constraint_flag`.
    pub general_constraint_indicator_low_44bits: u64,
    pub general_level_idc: u8,
    pub sub_layers: Vec<SubLayerProfileTierLevel>,
}

impl ProfileTierLevel {
    pub(crate) fn parse(
        r: &mut BitReader<'_>,
        profile_present_flag: bool,
        max_num_sub_layers_minus1: u8,
    ) -> Result<Self, ParserErrorH265> {
        if usize::from(max_num_sub_layers_minus1) >= MAX_SUB_LAYERS {
            return Err(ParserErrorH265::OutOfRange {
                field: "max_num_sub_layers_minus1",
                value: i64::from(max_num_sub_layers_minus1),
                min: 0,
                max: (MAX_SUB_LAYERS - 1) as i64,
            });
        }

        let mut ptl = Self::default();

        if profile_present_flag {
            ptl.general_profile_space = r.read_bits(2)? as u8;
            ptl.general_tier_flag = r.read_bit()?;
            ptl.general_profile_idc = r.read_bits(5)? as u8;
            ptl.general_profile_compatibility_flags = r.read_bits(32)?;
            ptl.general_progressive_source_flag = r.read_bit()?;
            ptl.general_interlaced_source_flag = r.read_bit()?;
            ptl.general_non_packed_constraint_flag = r.read_bit()?;
            ptl.general_frame_only_constraint_flag = r.read_bit()?;
            ptl.general_constraint_indicator_low_44bits = r.read_bits_u64(44)?;
        }

        ptl.general_level_idc = r.read_bits(8)? as u8;

        let sub_layer_count = usize::from(max_num_sub_layers_minus1);
        ptl.sub_layers = Vec::with_capacity(sub_layer_count);
        for _ in 0..sub_layer_count {
            let profile_present_flag = r.read_bit()?;
            let level_present_flag = r.read_bit()?;
            ptl.sub_layers.push(SubLayerProfileTierLevel {
                profile_present_flag,
                level_present_flag,
                ..Default::default()
            });
        }

        if sub_layer_count > 0 {
            for _ in sub_layer_count..8 {
                // reserved_zero_2bits[i]
                r.skip_bits(2)?;
            }
        }

        for sub in &mut ptl.sub_layers {
            if sub.profile_present_flag {
                sub.profile_space = r.read_bits(2)? as u8;
                sub.tier_flag = r.read_bit()?;
                sub.profile_idc = r.read_bits(5)? as u8;
                sub.profile_compatibility_flags = r.read_bits(32)?;
                sub.progressive_source_flag = r.read_bit()?;
                sub.interlaced_source_flag = r.read_bit()?;
                sub.non_packed_constraint_flag = r.read_bit()?;
                sub.frame_only_constraint_flag = r.read_bit()?;
                // 44 sub-layer constraint/reserved bits.
                r.skip_bits(44)?;
            }
            if sub.level_present_flag {
                sub.level_idc = r.read_bits(8)? as u8;
            }
        }

        Ok(ptl)
    }
}

/// DPB ordering limits per temporal sub-layer, matching Vulkan's
/// `StdVideoH265DecPicBufMgr`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SubLayerOrderingInfo {
    pub sub_layer_ordering_info_present_flag: bool,
    pub max_dec_pic_buffering_minus1: [u8; MAX_SUB_LAYERS],
    pub max_num_reorder_pics: [u8; MAX_SUB_LAYERS],
    pub max_latency_increase_plus1: [u32; MAX_SUB_LAYERS],
}

impl SubLayerOrderingInfo {
    pub(crate) fn parse(
        r: &mut BitReader<'_>,
        max_sub_layers_minus1: u8,
    ) -> Result<Self, ParserErrorH265> {
        let max_idx = usize::from(max_sub_layers_minus1);
        if max_idx >= MAX_SUB_LAYERS {
            return Err(ParserErrorH265::OutOfRange {
                field: "max_sub_layers_minus1",
                value: i64::from(max_sub_layers_minus1),
                min: 0,
                max: (MAX_SUB_LAYERS - 1) as i64,
            });
        }

        let present = r.read_bit()?;
        let mut info = Self {
            sub_layer_ordering_info_present_flag: present,
            ..Default::default()
        };

        let start = if present { 0 } else { max_idx };
        for i in start..=max_idx {
            let buffering = r.read_ue()?;
            if buffering > MAX_DEC_PIC_BUFFERING_MINUS1 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "max_dec_pic_buffering_minus1",
                    value: i64::from(buffering),
                    min: 0,
                    max: i64::from(MAX_DEC_PIC_BUFFERING_MINUS1),
                });
            }

            let reorder = r.read_ue()?;
            if reorder > buffering {
                return Err(ParserErrorH265::OutOfRange {
                    field: "max_num_reorder_pics",
                    value: i64::from(reorder),
                    min: 0,
                    max: i64::from(buffering),
                });
            }

            let latency = r.read_ue()?;
            if latency == u32::MAX {
                return Err(ParserErrorH265::OutOfRange {
                    field: "max_latency_increase_plus1",
                    value: i64::from(latency),
                    min: 0,
                    max: i64::from(u32::MAX - 1),
                });
            }

            info.max_dec_pic_buffering_minus1[i] = buffering as u8;
            info.max_num_reorder_pics[i] = reorder as u8;
            info.max_latency_increase_plus1[i] = latency;
        }

        // Per §7.4.3.1 / §7.4.3.2.1, when sub_layer_ordering_info_present_flag == 0,
        // lower sub-layers inherit the values of sub-layer `max_sub_layers_minus1`.
        if !present {
            for i in 0..max_idx {
                info.max_dec_pic_buffering_minus1[i] = info.max_dec_pic_buffering_minus1[max_idx];
                info.max_num_reorder_pics[i] = info.max_num_reorder_pics[max_idx];
                info.max_latency_increase_plus1[i] = info.max_latency_increase_plus1[max_idx];
            }
        }

        Ok(info)
    }
}

/// HEVC scaling lists in up-right diagonal scan order (ITU-T H.265 §7.3.4 / §7.4.5),
/// directly matching Vulkan's `StdVideoH265ScalingLists`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScalingLists {
    pub scaling_list_4x4: [[u8; 16]; 6],
    pub scaling_list_8x8: [[u8; 64]; 6],
    pub scaling_list_16x16: [[u8; 64]; 6],
    /// Index 0 corresponds to `matrixId = 0` (Intra Y), index 1 to `matrixId = 3` (Inter Y).
    pub scaling_list_32x32: [[u8; 64]; 2],
    pub scaling_list_dc_coef_16x16: [u8; 6],
    /// Index 0 corresponds to `matrixId = 0`, index 1 to `matrixId = 3`.
    pub scaling_list_dc_coef_32x32: [u8; 2],
}

impl ScalingLists {
    /// Returns the default HEVC scaling lists (ITU-T H.265 Tables 7-5 and 7-6),
    /// used when `scaling_list_enabled_flag == 1` and neither SPS nor PPS signals
    /// custom scaling list data.
    pub(crate) fn default_lists() -> Self {
        Self {
            scaling_list_4x4: [DEFAULT_SCALING_LIST_4X4; 6],
            scaling_list_8x8: [
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTER,
                DEFAULT_SCALING_LIST_8X8_INTER,
                DEFAULT_SCALING_LIST_8X8_INTER,
            ],
            scaling_list_16x16: [
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTER,
                DEFAULT_SCALING_LIST_8X8_INTER,
                DEFAULT_SCALING_LIST_8X8_INTER,
            ],
            scaling_list_32x32: [
                DEFAULT_SCALING_LIST_8X8_INTRA,
                DEFAULT_SCALING_LIST_8X8_INTER,
            ],
            scaling_list_dc_coef_16x16: [16; 6],
            scaling_list_dc_coef_32x32: [16; 2],
        }
    }

    /// Parses `scaling_list_data()` (ITU-T H.265 §7.3.4) and resolves all default
    /// and predicted matrices per §7.4.5.
    pub(crate) fn parse(r: &mut BitReader<'_>) -> Result<Self, ParserErrorH265> {
        let mut lists = Self::default_lists();

        for size_id in 0..4usize {
            let step = if size_id == 3 { 3 } else { 1 };
            let mut matrix_id = 0usize;
            while matrix_id < 6 {
                let pred_mode_flag = r.read_bit()?;
                if !pred_mode_flag {
                    let delta = r.read_ue()?;
                    let max_delta = (matrix_id / step) as u32;
                    if delta > max_delta {
                        return Err(ParserErrorH265::OutOfRange {
                            field: "scaling_list_pred_matrix_id_delta",
                            value: i64::from(delta),
                            min: 0,
                            max: i64::from(max_delta),
                        });
                    }
                    let ref_matrix_id = matrix_id - (delta as usize) * step;

                    if delta == 0 {
                        // Use default scaling list (and DC = 16 for 16x16 and 32x32).
                        let default_8x8 = if matrix_id < 3 {
                            DEFAULT_SCALING_LIST_8X8_INTRA
                        } else {
                            DEFAULT_SCALING_LIST_8X8_INTER
                        };
                        match size_id {
                            0 => lists.scaling_list_4x4[matrix_id] = DEFAULT_SCALING_LIST_4X4,
                            1 => lists.scaling_list_8x8[matrix_id] = default_8x8,
                            2 => {
                                lists.scaling_list_16x16[matrix_id] = default_8x8;
                                lists.scaling_list_dc_coef_16x16[matrix_id] = 16;
                            }
                            3 => {
                                let idx = matrix_id / 3;
                                lists.scaling_list_32x32[idx] = default_8x8;
                                lists.scaling_list_dc_coef_32x32[idx] = 16;
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        // Copy from ref_matrix_id within the same size_id.
                        match size_id {
                            0 => {
                                lists.scaling_list_4x4[matrix_id] =
                                    lists.scaling_list_4x4[ref_matrix_id];
                            }
                            1 => {
                                lists.scaling_list_8x8[matrix_id] =
                                    lists.scaling_list_8x8[ref_matrix_id];
                            }
                            2 => {
                                lists.scaling_list_16x16[matrix_id] =
                                    lists.scaling_list_16x16[ref_matrix_id];
                                lists.scaling_list_dc_coef_16x16[matrix_id] =
                                    lists.scaling_list_dc_coef_16x16[ref_matrix_id];
                            }
                            3 => {
                                let dst = matrix_id / 3;
                                let src = ref_matrix_id / 3;
                                lists.scaling_list_32x32[dst] = lists.scaling_list_32x32[src];
                                lists.scaling_list_dc_coef_32x32[dst] =
                                    lists.scaling_list_dc_coef_32x32[src];
                            }
                            _ => unreachable!(),
                        }
                    }
                } else {
                    let mut next_coef: i32 = 8;
                    let coef_num = if size_id == 0 { 16 } else { 64 };

                    if size_id > 1 {
                        let dc_coef_minus8 = r.read_se()?;
                        if !(-7..=247).contains(&dc_coef_minus8) {
                            return Err(ParserErrorH265::OutOfRange {
                                field: "scaling_list_dc_coef_minus8",
                                value: i64::from(dc_coef_minus8),
                                min: -7,
                                max: 247,
                            });
                        }
                        next_coef = dc_coef_minus8 + 8;
                        match size_id {
                            2 => lists.scaling_list_dc_coef_16x16[matrix_id] = next_coef as u8,
                            3 => lists.scaling_list_dc_coef_32x32[matrix_id / 3] = next_coef as u8,
                            _ => unreachable!(),
                        }
                    }

                    let dst: &mut [u8] = match size_id {
                        0 => &mut lists.scaling_list_4x4[matrix_id],
                        1 => &mut lists.scaling_list_8x8[matrix_id],
                        2 => &mut lists.scaling_list_16x16[matrix_id],
                        3 => &mut lists.scaling_list_32x32[matrix_id / 3],
                        _ => unreachable!(),
                    };

                    for slot in dst.iter_mut().take(coef_num) {
                        let delta_coef = r.read_se()?;
                        if !(-128..=127).contains(&delta_coef) {
                            return Err(ParserErrorH265::OutOfRange {
                                field: "scaling_list_delta_coef",
                                value: i64::from(delta_coef),
                                min: -128,
                                max: 127,
                            });
                        }
                        next_coef = (next_coef + delta_coef + 256) % 256;
                        if next_coef == 0 {
                            return Err(ParserErrorH265::OutOfRange {
                                field: "scaling_list_coef",
                                value: 0,
                                min: 1,
                                max: 255,
                            });
                        }
                        *slot = next_coef as u8;
                    }
                }

                matrix_id += step;
            }
        }

        Ok(lists)
    }
}

/// Short-term reference picture set (ITU-T H.265 §7.3.7 & §7.4.8).
///
/// Stores both the raw inter-RPS prediction syntax fields (needed by Vulkan's
/// `StdVideoH265ShortTermRefPicSet`) and the fully derived `DeltaPocS0`/`S1`
/// and `UsedByCurrPicS0`/`S1` arrays (needed for RPS derivation and decoding).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ShortTermRefPicSet {
    pub inter_ref_pic_set_prediction_flag: bool,
    pub delta_idx_minus1: u8,
    pub delta_rps_sign: bool,
    pub abs_delta_rps_minus1: u16,
    /// Bit `j` is `used_by_curr_pic_flag[j]` (only meaningful when
    /// `inter_ref_pic_set_prediction_flag` is `true`).
    pub used_by_curr_pic_flag_mask: u16,
    /// Bit `j` is `use_delta_flag[j]` (inferred `1` when `used_by_curr_pic_flag[j]` is `1`).
    pub use_delta_flag_mask: u16,
    /// `NumDeltaPocs[RefRpsIdx]` when `inter_ref_pic_set_prediction_flag` is `true`; `0` otherwise.
    pub num_delta_pocs_of_ref_rps_idx: u8,

    /// Derived `NumNegativePics` (`<= 15`).
    pub num_negative_pics: u8,
    /// Derived `NumPositivePics` (`<= 15`, `num_negative_pics + num_positive_pics <= 15`).
    pub num_positive_pics: u8,
    /// Derived `DeltaPocS0[0..num_negative_pics]` (strictly decreasing negative values).
    pub delta_poc_s0: [i32; 16],
    /// Derived `UsedByCurrPicS0[0..num_negative_pics]`.
    pub used_by_curr_pic_s0: [bool; 16],
    /// Derived `DeltaPocS1[0..num_positive_pics]` (strictly increasing positive values).
    pub delta_poc_s1: [i32; 16],
    /// Derived `UsedByCurrPicS1[0..num_positive_pics]`.
    pub used_by_curr_pic_s1: [bool; 16],
    /// Syntax `delta_poc_s0_minus1[0..num_negative_pics]` (explicitly parsed when
    /// `!inter_ref_pic_set_prediction_flag`, or derived from `delta_poc_s0` when predicted).
    pub delta_poc_s0_minus1: [u16; 16],
    /// Syntax `delta_poc_s1_minus1[0..num_positive_pics]`.
    pub delta_poc_s1_minus1: [u16; 16],
}

impl ShortTermRefPicSet {
    /// Total number of pictures in this short-term RPS (`NumDeltaPocs`).
    #[inline]
    pub(crate) fn num_delta_pocs(&self) -> u8 {
        self.num_negative_pics + self.num_positive_pics
    }

    /// Valid slice of derived `DeltaPocS0` values.
    #[inline]
    pub(crate) fn negative_delta_pocs(&self) -> &[i32] {
        &self.delta_poc_s0[..usize::from(self.num_negative_pics)]
    }

    /// Valid slice of derived `UsedByCurrPicS0` flags.
    #[inline]
    pub(crate) fn negative_used_flags(&self) -> &[bool] {
        &self.used_by_curr_pic_s0[..usize::from(self.num_negative_pics)]
    }

    /// Valid slice of derived `DeltaPocS1` values.
    #[inline]
    pub(crate) fn positive_delta_pocs(&self) -> &[i32] {
        &self.delta_poc_s1[..usize::from(self.num_positive_pics)]
    }

    /// Valid slice of derived `UsedByCurrPicS1` flags.
    #[inline]
    pub(crate) fn positive_used_flags(&self) -> &[bool] {
        &self.used_by_curr_pic_s1[..usize::from(self.num_positive_pics)]
    }

    /// Bitmask of `used_by_curr_pic_s0_flag` matching Vulkan's
    /// `StdVideoH265ShortTermRefPicSet::used_by_curr_pic_s0_flag`.
    pub(crate) fn used_by_curr_pic_s0_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (i, &used) in self.negative_used_flags().iter().enumerate() {
            if used {
                mask |= 1 << i;
            }
        }
        mask
    }

    /// Bitmask of `used_by_curr_pic_s1_flag` matching Vulkan's
    /// `StdVideoH265ShortTermRefPicSet::used_by_curr_pic_s1_flag`.
    pub(crate) fn used_by_curr_pic_s1_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (i, &used) in self.positive_used_flags().iter().enumerate() {
            if used {
                mask |= 1 << i;
            }
        }
        mask
    }

    /// Parses `st_ref_pic_set(st_rps_idx)` (ITU-T H.265 §7.3.7) and derives
    /// `NumNegativePics`, `NumPositivePics`, `DeltaPocS0`/`S1`, and
    /// `UsedByCurrPicS0`/`S1` per §7.4.8.
    ///
    /// - `st_rps_idx`: index in `0..=num_short_term_ref_pic_sets` (equals
    ///   `num_short_term_ref_pic_sets` when parsing an inline slice-header RPS).
    /// - `num_short_term_ref_pic_sets`: total SPS short-term RPS count (`<= 64`).
    /// - `prev_sets`: previously parsed SPS short-term RPS entries (`len >= st_rps_idx`).
    /// - `max_num_pics`: upper bound on `NumNegativePics + NumPositivePics`
    ///   (`sps_max_dec_pic_buffering_minus1[sps_max_sub_layers_minus1]`, clamped `<= 15`).
    pub(crate) fn parse(
        r: &mut BitReader<'_>,
        st_rps_idx: usize,
        num_short_term_ref_pic_sets: usize,
        prev_sets: &[Self],
        max_num_pics: usize,
    ) -> Result<Self, ParserErrorH265> {
        let max_pics = max_num_pics.min(MAX_SHORT_TERM_RPS_PICS);
        let inter_pred = if st_rps_idx != 0 {
            r.read_bit()?
        } else {
            false
        };

        let mut rps = Self {
            inter_ref_pic_set_prediction_flag: inter_pred,
            ..Default::default()
        };

        if inter_pred {
            let delta_idx_minus1 = if st_rps_idx == num_short_term_ref_pic_sets {
                let v = r.read_ue()?;
                if v as usize >= st_rps_idx {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "delta_idx_minus1",
                        value: i64::from(v),
                        min: 0,
                        max: st_rps_idx.saturating_sub(1) as i64,
                    });
                }
                v as usize
            } else {
                0
            };

            let ref_rps_idx = st_rps_idx - (delta_idx_minus1 + 1);
            let ref_rps =
                prev_sets
                    .get(ref_rps_idx)
                    .ok_or(ParserErrorH265::InvalidShortTermRps(
                        "reference short-term RPS index out of bounds",
                    ))?;

            let delta_rps_sign = r.read_bit()?;
            let abs_delta_rps_minus1 = r.read_ue()?;
            if abs_delta_rps_minus1 > MAX_DELTA_POC_MINUS1 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "abs_delta_rps_minus1",
                    value: i64::from(abs_delta_rps_minus1),
                    min: 0,
                    max: i64::from(MAX_DELTA_POC_MINUS1),
                });
            }

            let num_delta_pocs_ref = usize::from(ref_rps.num_delta_pocs());
            if num_delta_pocs_ref > MAX_SHORT_TERM_RPS_PICS {
                return Err(ParserErrorH265::InvalidShortTermRps(
                    "reference short-term RPS exceeds 15 pictures",
                ));
            }

            let mut used_by_curr_pic_flag = [false; 16];
            let mut use_delta_flag = [false; 16];
            let mut used_mask = 0u16;
            let mut use_delta_mask = 0u16;

            for j in 0..=num_delta_pocs_ref {
                let used = r.read_bit()?;
                let use_delta = if !used { r.read_bit()? } else { true };
                used_by_curr_pic_flag[j] = used;
                use_delta_flag[j] = use_delta;
                if used {
                    used_mask |= 1 << j;
                }
                if use_delta {
                    use_delta_mask |= 1 << j;
                }
            }

            rps.delta_idx_minus1 = delta_idx_minus1 as u8;
            rps.delta_rps_sign = delta_rps_sign;
            rps.abs_delta_rps_minus1 = abs_delta_rps_minus1 as u16;
            rps.used_by_curr_pic_flag_mask = used_mask;
            rps.use_delta_flag_mask = use_delta_mask;
            rps.num_delta_pocs_of_ref_rps_idx = num_delta_pocs_ref as u8;

            // Equation (7-59): deltaRps = (1 - 2 * delta_rps_sign) * (abs_delta_rps_minus1 + 1)
            let delta_rps: i32 = if delta_rps_sign {
                -(abs_delta_rps_minus1 as i32 + 1)
            } else {
                abs_delta_rps_minus1 as i32 + 1
            };

            let ref_neg = usize::from(ref_rps.num_negative_pics);
            let ref_pos = usize::from(ref_rps.num_positive_pics);

            // Equation (7-61): derive DeltaPocS0, UsedByCurrPicS0, NumNegativePics.
            let mut neg_count = 0usize;
            for j in (0..ref_pos).rev() {
                let d_poc = ref_rps.delta_poc_s1[j]
                    .checked_add(delta_rps)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS0 overflow"))?;
                if d_poc < 0 && use_delta_flag[ref_neg + j] {
                    if neg_count >= max_pics {
                        return Err(ParserErrorH265::InvalidShortTermRps(
                            "derived NumNegativePics exceeds DPB limit",
                        ));
                    }
                    rps.delta_poc_s0[neg_count] = d_poc;
                    rps.used_by_curr_pic_s0[neg_count] = used_by_curr_pic_flag[ref_neg + j];
                    neg_count += 1;
                }
            }
            if delta_rps < 0 && use_delta_flag[num_delta_pocs_ref] {
                if neg_count >= max_pics {
                    return Err(ParserErrorH265::InvalidShortTermRps(
                        "derived NumNegativePics exceeds DPB limit",
                    ));
                }
                rps.delta_poc_s0[neg_count] = delta_rps;
                rps.used_by_curr_pic_s0[neg_count] = used_by_curr_pic_flag[num_delta_pocs_ref];
                neg_count += 1;
            }
            for j in 0..ref_neg {
                let d_poc = ref_rps.delta_poc_s0[j]
                    .checked_add(delta_rps)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS0 overflow"))?;
                if d_poc < 0 && use_delta_flag[j] {
                    if neg_count >= max_pics {
                        return Err(ParserErrorH265::InvalidShortTermRps(
                            "derived NumNegativePics exceeds DPB limit",
                        ));
                    }
                    rps.delta_poc_s0[neg_count] = d_poc;
                    rps.used_by_curr_pic_s0[neg_count] = used_by_curr_pic_flag[j];
                    neg_count += 1;
                }
            }
            rps.num_negative_pics = neg_count as u8;

            // Equation (7-62): derive DeltaPocS1, UsedByCurrPicS1, NumPositivePics.
            let mut pos_count = 0usize;
            for j in (0..ref_neg).rev() {
                let d_poc = ref_rps.delta_poc_s0[j]
                    .checked_add(delta_rps)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS1 overflow"))?;
                if d_poc > 0 && use_delta_flag[j] {
                    if neg_count + pos_count >= max_pics {
                        return Err(ParserErrorH265::InvalidShortTermRps(
                            "derived NumNegativePics + NumPositivePics exceeds DPB limit",
                        ));
                    }
                    rps.delta_poc_s1[pos_count] = d_poc;
                    rps.used_by_curr_pic_s1[pos_count] = used_by_curr_pic_flag[j];
                    pos_count += 1;
                }
            }
            if delta_rps > 0 && use_delta_flag[num_delta_pocs_ref] {
                if neg_count + pos_count >= max_pics {
                    return Err(ParserErrorH265::InvalidShortTermRps(
                        "derived NumNegativePics + NumPositivePics exceeds DPB limit",
                    ));
                }
                rps.delta_poc_s1[pos_count] = delta_rps;
                rps.used_by_curr_pic_s1[pos_count] = used_by_curr_pic_flag[num_delta_pocs_ref];
                pos_count += 1;
            }
            for j in 0..ref_pos {
                let d_poc = ref_rps.delta_poc_s1[j]
                    .checked_add(delta_rps)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS1 overflow"))?;
                if d_poc > 0 && use_delta_flag[ref_neg + j] {
                    if neg_count + pos_count >= max_pics {
                        return Err(ParserErrorH265::InvalidShortTermRps(
                            "derived NumNegativePics + NumPositivePics exceeds DPB limit",
                        ));
                    }
                    rps.delta_poc_s1[pos_count] = d_poc;
                    rps.used_by_curr_pic_s1[pos_count] = used_by_curr_pic_flag[ref_neg + j];
                    pos_count += 1;
                }
            }
            rps.num_positive_pics = pos_count as u8;

            // Populate delta_poc_s0_minus1 / delta_poc_s1_minus1 from derived deltas
            // for callers that want flattened deltas.
            for i in 0..neg_count {
                let diff = if i == 0 {
                    -i64::from(rps.delta_poc_s0[0]) - 1
                } else {
                    i64::from(rps.delta_poc_s0[i - 1]) - i64::from(rps.delta_poc_s0[i]) - 1
                };
                rps.delta_poc_s0_minus1[i] = u16::try_from(diff).map_err(|_| {
                    ParserErrorH265::InvalidShortTermRps(
                        "derived delta_poc_s0_minus1 out of u16 range",
                    )
                })?;
            }
            for i in 0..pos_count {
                let diff = if i == 0 {
                    i64::from(rps.delta_poc_s1[0]) - 1
                } else {
                    i64::from(rps.delta_poc_s1[i]) - i64::from(rps.delta_poc_s1[i - 1]) - 1
                };
                rps.delta_poc_s1_minus1[i] = u16::try_from(diff).map_err(|_| {
                    ParserErrorH265::InvalidShortTermRps(
                        "derived delta_poc_s1_minus1 out of u16 range",
                    )
                })?;
            }
        } else {
            let num_negative_pics = r.read_ue()? as usize;
            if num_negative_pics > max_pics {
                return Err(ParserErrorH265::OutOfRange {
                    field: "num_negative_pics",
                    value: num_negative_pics as i64,
                    min: 0,
                    max: max_pics as i64,
                });
            }
            let num_positive_pics = r.read_ue()? as usize;
            if num_positive_pics > max_pics - num_negative_pics {
                return Err(ParserErrorH265::OutOfRange {
                    field: "num_positive_pics",
                    value: num_positive_pics as i64,
                    min: 0,
                    max: (max_pics - num_negative_pics) as i64,
                });
            }

            rps.num_negative_pics = num_negative_pics as u8;
            rps.num_positive_pics = num_positive_pics as u8;

            let mut prev_delta = 0i32;
            for i in 0..num_negative_pics {
                let delta_minus1 = r.read_ue()?;
                if delta_minus1 > MAX_DELTA_POC_MINUS1 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "delta_poc_s0_minus1",
                        value: i64::from(delta_minus1),
                        min: 0,
                        max: i64::from(MAX_DELTA_POC_MINUS1),
                    });
                }
                let used = r.read_bit()?;
                prev_delta = prev_delta
                    .checked_sub(delta_minus1 as i32 + 1)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS0 underflow"))?;
                rps.delta_poc_s0_minus1[i] = delta_minus1 as u16;
                rps.delta_poc_s0[i] = prev_delta;
                rps.used_by_curr_pic_s0[i] = used;
            }

            let mut prev_delta = 0i32;
            for i in 0..num_positive_pics {
                let delta_minus1 = r.read_ue()?;
                if delta_minus1 > MAX_DELTA_POC_MINUS1 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "delta_poc_s1_minus1",
                        value: i64::from(delta_minus1),
                        min: 0,
                        max: i64::from(MAX_DELTA_POC_MINUS1),
                    });
                }
                let used = r.read_bit()?;
                prev_delta = prev_delta
                    .checked_add(delta_minus1 as i32 + 1)
                    .ok_or(ParserErrorH265::InvalidShortTermRps("DeltaPocS1 overflow"))?;
                rps.delta_poc_s1_minus1[i] = delta_minus1 as u16;
                rps.delta_poc_s1[i] = prev_delta;
                rps.used_by_curr_pic_s1[i] = used;
            }
        }

        Ok(rps)
    }
}

/// Common HRD presence flags carried across VPS `hrd_parameters()` calls when
/// `cprms_present_flag[i] == 0` (ITU-T H.265 §7.4.3.1 / §E.2.2).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HrdCommonFlags {
    pub nal_hrd_parameters_present_flag: bool,
    pub vcl_hrd_parameters_present_flag: bool,
    pub sub_pic_hrd_params_present_flag: bool,
}

/// Parses and skips `hrd_parameters(common_inf_present_flag, max_num_sub_layers_minus1)`
/// (ITU-T H.265 §E.2.2 & §E.2.3), enforcing spec bounds on all loop counts.
pub(crate) fn skip_hrd_parameters(
    r: &mut BitReader<'_>,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
    inherited: Option<HrdCommonFlags>,
) -> Result<HrdCommonFlags, ParserErrorH265> {
    if usize::from(max_num_sub_layers_minus1) >= MAX_SUB_LAYERS {
        return Err(ParserErrorH265::OutOfRange {
            field: "max_num_sub_layers_minus1",
            value: i64::from(max_num_sub_layers_minus1),
            min: 0,
            max: (MAX_SUB_LAYERS - 1) as i64,
        });
    }

    let flags = if common_inf_present_flag {
        let nal = r.read_bit()?;
        let vcl = r.read_bit()?;
        let mut sub_pic = false;
        if nal || vcl {
            sub_pic = r.read_bit()?;
            if sub_pic {
                // tick_divisor_minus2 (8) + du_cpb_removal_delay_increment_length_minus1 (5)
                // + sub_pic_cpb_params_in_pic_timing_sei_flag (1) + dpb_output_delay_du_length_minus1 (5)
                r.skip_bits(19)?;
            }
            // bit_rate_scale (4) + cpb_size_scale (4)
            r.skip_bits(8)?;
            if sub_pic {
                // cpb_size_du_scale (4)
                r.skip_bits(4)?;
            }
            // initial_cpb_removal_delay_length_minus1 (5)
            // + au_cpb_removal_delay_length_minus1 (5)
            // + dpb_output_delay_length_minus1 (5)
            r.skip_bits(15)?;
        }
        HrdCommonFlags {
            nal_hrd_parameters_present_flag: nal,
            vcl_hrd_parameters_present_flag: vcl,
            sub_pic_hrd_params_present_flag: sub_pic,
        }
    } else {
        inherited.unwrap_or_default()
    };

    for _ in 0..=max_num_sub_layers_minus1 {
        let fixed_pic_rate_general_flag = r.read_bit()?;
        let fixed_pic_rate_within_cvs_flag = if !fixed_pic_rate_general_flag {
            r.read_bit()?
        } else {
            true
        };

        let low_delay_hrd_flag = if fixed_pic_rate_within_cvs_flag {
            let elem_dur = r.read_ue()?;
            if elem_dur > 2047 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "elemental_duration_in_tc_minus1",
                    value: i64::from(elem_dur),
                    min: 0,
                    max: 2047,
                });
            }
            false
        } else {
            r.read_bit()?
        };

        let cpb_cnt_minus1 = if !low_delay_hrd_flag {
            let cpb = r.read_ue()?;
            if cpb > MAX_CPB_CNT_MINUS1 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "cpb_cnt_minus1",
                    value: i64::from(cpb),
                    min: 0,
                    max: i64::from(MAX_CPB_CNT_MINUS1),
                });
            }
            cpb
        } else {
            0
        };

        if flags.nal_hrd_parameters_present_flag {
            skip_sub_layer_hrd_parameters(
                r,
                cpb_cnt_minus1,
                flags.sub_pic_hrd_params_present_flag,
            )?;
        }
        if flags.vcl_hrd_parameters_present_flag {
            skip_sub_layer_hrd_parameters(
                r,
                cpb_cnt_minus1,
                flags.sub_pic_hrd_params_present_flag,
            )?;
        }
    }

    Ok(flags)
}

fn skip_sub_layer_hrd_parameters(
    r: &mut BitReader<'_>,
    cpb_cnt_minus1: u32,
    sub_pic_hrd_params_present_flag: bool,
) -> Result<(), ParserErrorH265> {
    for _ in 0..=cpb_cnt_minus1 {
        let _bit_rate_value_minus1 = r.read_ue()?;
        let _cpb_size_value_minus1 = r.read_ue()?;
        if sub_pic_hrd_params_present_flag {
            let _cpb_size_du_value_minus1 = r.read_ue()?;
            let _bit_rate_du_value_minus1 = r.read_ue()?;
        }
        let _cbr_flag = r.read_bit()?;
    }
    Ok(())
}
