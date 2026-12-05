use super::{
    ParserErrorH265,
    bitstream::{BitReader, ceil_log2},
    common::{
        MAX_LONG_TERM_REF_PIC_SETS_SPS, MAX_SHORT_TERM_REF_PIC_SETS, MAX_SUB_LAYERS,
        ProfileTierLevel, ScalingLists, ShortTermRefPicSet, SubLayerOrderingInfo,
        skip_hrd_parameters,
    },
};

/// Upper bound on picture width/height in luma samples to avoid arithmetic overflow
/// in CTB / cropping calculations (well above HEVC Level 6.2 limits).
const MAX_PIC_DIMENSION_SAMPLES: u32 = 65_536;

/// Conformance cropping window in units of `SubWidthC` / `SubHeightC` (ITU-T H.265 §7.4.3.2.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ConformanceWindow {
    pub left_offset: u32,
    pub right_offset: u32,
    pub top_offset: u32,
    pub bottom_offset: u32,
}

/// PCM coding parameters signaled in SPS when `pcm_enabled_flag == 1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PcmParams {
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: bool,
}

/// Long-term reference picture entry signaled in the SPS.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LongTermRefPicSps {
    pub poc_lsb: u16,
    pub used_by_curr_pic: bool,
}

/// `sps_range_extension()` syntax flags (ITU-T H.265 §7.3.2.2.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SpsRangeExtension {
    pub transform_skip_rotation_enabled_flag: bool,
    pub transform_skip_context_enabled_flag: bool,
    pub implicit_rdpcm_enabled_flag: bool,
    pub explicit_rdpcm_enabled_flag: bool,
    pub extended_precision_processing_flag: bool,
    pub intra_smoothing_disabled_flag: bool,
    pub high_precision_offsets_enabled_flag: bool,
    pub persistent_rice_adaptation_enabled_flag: bool,
    pub cabac_bypass_alignment_enabled_flag: bool,
}

/// Video Usability Information parameters (ITU-T H.265 §E.2.1), covering all
/// fields required by Vulkan's `StdVideoH265SequenceParameterSetVui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VuiParameters {
    pub aspect_ratio_info_present_flag: bool,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,

    pub overscan_info_present_flag: bool,
    pub overscan_appropriate_flag: bool,

    pub video_signal_type_present_flag: bool,
    pub video_format: u8,
    pub video_full_range_flag: bool,
    pub colour_description_present_flag: bool,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coeffs: u8,

    pub chroma_loc_info_present_flag: bool,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,

    pub neutral_chroma_indication_flag: bool,
    pub field_seq_flag: bool,
    pub frame_field_info_present_flag: bool,

    pub default_display_window_flag: bool,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,

    pub vui_timing_info_present_flag: bool,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_poc_proportional_to_timing_flag: bool,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub vui_hrd_parameters_present_flag: bool,

    pub bitstream_restriction_flag: bool,
    pub tiles_fixed_structure_flag: bool,
    pub motion_vectors_over_pic_boundaries_flag: bool,
    pub restricted_ref_pic_lists_flag: bool,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
}

impl Default for VuiParameters {
    fn default() -> Self {
        Self {
            aspect_ratio_info_present_flag: false,
            aspect_ratio_idc: 0,
            sar_width: 0,
            sar_height: 0,
            overscan_info_present_flag: false,
            overscan_appropriate_flag: false,
            video_signal_type_present_flag: false,
            video_format: 5, // Unspecified (H.265 §E.3.1)
            video_full_range_flag: false,
            colour_description_present_flag: false,
            colour_primaries: 2,         // Unspecified (H.265 §E.3.1)
            transfer_characteristics: 2, // Unspecified
            matrix_coeffs: 2,            // Unspecified
            chroma_loc_info_present_flag: false,
            chroma_sample_loc_type_top_field: 0,
            chroma_sample_loc_type_bottom_field: 0,
            neutral_chroma_indication_flag: false,
            field_seq_flag: false,
            frame_field_info_present_flag: false,
            default_display_window_flag: false,
            def_disp_win_left_offset: 0,
            def_disp_win_right_offset: 0,
            def_disp_win_top_offset: 0,
            def_disp_win_bottom_offset: 0,
            vui_timing_info_present_flag: false,
            vui_num_units_in_tick: 0,
            vui_time_scale: 0,
            vui_poc_proportional_to_timing_flag: false,
            vui_num_ticks_poc_diff_one_minus1: 0,
            vui_hrd_parameters_present_flag: false,
            bitstream_restriction_flag: false,
            tiles_fixed_structure_flag: false,
            motion_vectors_over_pic_boundaries_flag: true,
            restricted_ref_pic_lists_flag: false,
            min_spatial_segmentation_idc: 0,
            max_bytes_per_pic_denom: 2,
            max_bits_per_min_cu_denom: 1,
            log2_max_mv_length_horizontal: 15,
            log2_max_mv_length_vertical: 15,
        }
    }
}

impl VuiParameters {
    fn parse(
        r: &mut BitReader<'_>,
        sps_max_sub_layers_minus1: u8,
    ) -> Result<Self, ParserErrorH265> {
        let aspect_ratio_info_present_flag = r.read_bit()?;
        let mut vui = Self {
            aspect_ratio_info_present_flag,
            ..Self::default()
        };
        if vui.aspect_ratio_info_present_flag {
            vui.aspect_ratio_idc = r.read_bits(8)? as u8;
            if vui.aspect_ratio_idc == 255 {
                vui.sar_width = r.read_bits(16)? as u16;
                vui.sar_height = r.read_bits(16)? as u16;
            }
        }

        vui.overscan_info_present_flag = r.read_bit()?;
        if vui.overscan_info_present_flag {
            vui.overscan_appropriate_flag = r.read_bit()?;
        }

        vui.video_signal_type_present_flag = r.read_bit()?;
        if vui.video_signal_type_present_flag {
            vui.video_format = r.read_bits(3)? as u8;
            vui.video_full_range_flag = r.read_bit()?;
            vui.colour_description_present_flag = r.read_bit()?;
            if vui.colour_description_present_flag {
                vui.colour_primaries = r.read_bits(8)? as u8;
                vui.transfer_characteristics = r.read_bits(8)? as u8;
                vui.matrix_coeffs = r.read_bits(8)? as u8;
            }
        }

        vui.chroma_loc_info_present_flag = r.read_bit()?;
        if vui.chroma_loc_info_present_flag {
            let top = r.read_ue()?;
            if top > 5 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "chroma_sample_loc_type_top_field",
                    value: i64::from(top),
                    min: 0,
                    max: 5,
                });
            }
            let bottom = r.read_ue()?;
            if bottom > 5 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "chroma_sample_loc_type_bottom_field",
                    value: i64::from(bottom),
                    min: 0,
                    max: 5,
                });
            }
            vui.chroma_sample_loc_type_top_field = top as u8;
            vui.chroma_sample_loc_type_bottom_field = bottom as u8;
        }

        vui.neutral_chroma_indication_flag = r.read_bit()?;
        vui.field_seq_flag = r.read_bit()?;
        vui.frame_field_info_present_flag = r.read_bit()?;

        vui.default_display_window_flag = r.read_bit()?;
        if vui.default_display_window_flag {
            vui.def_disp_win_left_offset = read_ue_u16(r, "def_disp_win_left_offset")?;
            vui.def_disp_win_right_offset = read_ue_u16(r, "def_disp_win_right_offset")?;
            vui.def_disp_win_top_offset = read_ue_u16(r, "def_disp_win_top_offset")?;
            vui.def_disp_win_bottom_offset = read_ue_u16(r, "def_disp_win_bottom_offset")?;
        }

        vui.vui_timing_info_present_flag = r.read_bit()?;
        if vui.vui_timing_info_present_flag {
            vui.vui_num_units_in_tick = r.read_bits(32)?;
            vui.vui_time_scale = r.read_bits(32)?;
            vui.vui_poc_proportional_to_timing_flag = r.read_bit()?;
            if vui.vui_poc_proportional_to_timing_flag {
                let ticks = r.read_ue()?;
                if ticks == u32::MAX {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "vui_num_ticks_poc_diff_one_minus1",
                        value: i64::from(ticks),
                        min: 0,
                        max: i64::from(u32::MAX - 1),
                    });
                }
                vui.vui_num_ticks_poc_diff_one_minus1 = ticks;
            }
            vui.vui_hrd_parameters_present_flag = r.read_bit()?;
            if vui.vui_hrd_parameters_present_flag {
                skip_hrd_parameters(r, true, sps_max_sub_layers_minus1, None)?;
            }
        }

        vui.bitstream_restriction_flag = r.read_bit()?;
        if vui.bitstream_restriction_flag {
            vui.tiles_fixed_structure_flag = r.read_bit()?;
            vui.motion_vectors_over_pic_boundaries_flag = r.read_bit()?;
            vui.restricted_ref_pic_lists_flag = r.read_bit()?;

            let min_spatial = r.read_ue()?;
            if min_spatial > 4095 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "min_spatial_segmentation_idc",
                    value: i64::from(min_spatial),
                    min: 0,
                    max: 4095,
                });
            }
            vui.min_spatial_segmentation_idc = min_spatial as u16;

            let max_bytes = r.read_ue()?;
            if max_bytes > 16 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "max_bytes_per_pic_denom",
                    value: i64::from(max_bytes),
                    min: 0,
                    max: 16,
                });
            }
            vui.max_bytes_per_pic_denom = max_bytes as u8;

            let max_bits = r.read_ue()?;
            if max_bits > 16 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "max_bits_per_min_cu_denom",
                    value: i64::from(max_bits),
                    min: 0,
                    max: 16,
                });
            }
            vui.max_bits_per_min_cu_denom = max_bits as u8;

            let mv_h = r.read_ue()?;
            if mv_h > 16 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_max_mv_length_horizontal",
                    value: i64::from(mv_h),
                    min: 0,
                    max: 16,
                });
            }
            vui.log2_max_mv_length_horizontal = mv_h as u8;

            let mv_v = r.read_ue()?;
            if mv_v > 16 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_max_mv_length_vertical",
                    value: i64::from(mv_v),
                    min: 0,
                    max: 16,
                });
            }
            vui.log2_max_mv_length_vertical = mv_v as u8;
        }

        Ok(vui)
    }
}

/// Parsed HEVC Sequence Parameter Set (ITU-T H.265 §7.3.2.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Sps {
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conformance_window: Option<ConformanceWindow>,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sub_layer_ordering_info: SubLayerOrderingInfo,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled_flag: bool,
    pub sps_scaling_list_data_present_flag: bool,
    pub scaling_lists: Option<ScalingLists>,
    pub amp_enabled_flag: bool,
    pub sample_adaptive_offset_enabled_flag: bool,
    pub pcm: Option<PcmParams>,
    pub short_term_ref_pic_sets: Vec<ShortTermRefPicSet>,
    pub long_term_ref_pics_present_flag: bool,
    pub long_term_ref_pics: Vec<LongTermRefPicSps>,
    pub sps_temporal_mvp_enabled_flag: bool,
    pub strong_intra_smoothing_enabled_flag: bool,
    pub vui: Option<VuiParameters>,
    pub sps_extension_present_flag: bool,
    pub sps_range_extension: Option<SpsRangeExtension>,
    pub sps_multilayer_extension_flag: bool,
    pub sps_3d_extension_flag: bool,
    pub sps_scc_extension_flag: bool,
    pub sps_extension_4bits: u8,
}

impl Sps {
    /// Parses an SPS from an extracted RBSP slice (starting immediately after
    /// the 2-byte HEVC NAL unit header).
    pub(crate) fn parse(rbsp: &[u8]) -> Result<Self, ParserErrorH265> {
        let mut r = BitReader::new(rbsp);

        let sps_video_parameter_set_id = r.read_bits(4)? as u8;
        let sps_max_sub_layers_minus1 = r.read_bits(3)? as u8;
        if usize::from(sps_max_sub_layers_minus1) >= MAX_SUB_LAYERS {
            return Err(ParserErrorH265::OutOfRange {
                field: "sps_max_sub_layers_minus1",
                value: i64::from(sps_max_sub_layers_minus1),
                min: 0,
                max: (MAX_SUB_LAYERS - 1) as i64,
            });
        }
        let sps_temporal_id_nesting_flag = r.read_bit()?;

        let profile_tier_level = ProfileTierLevel::parse(&mut r, true, sps_max_sub_layers_minus1)?;

        let sps_seq_parameter_set_id = r.read_ue()?;
        if sps_seq_parameter_set_id > 15 {
            return Err(ParserErrorH265::OutOfRange {
                field: "sps_seq_parameter_set_id",
                value: i64::from(sps_seq_parameter_set_id),
                min: 0,
                max: 15,
            });
        }

        let chroma_format_idc = r.read_ue()?;
        if chroma_format_idc > 3 {
            return Err(ParserErrorH265::OutOfRange {
                field: "chroma_format_idc",
                value: i64::from(chroma_format_idc),
                min: 0,
                max: 3,
            });
        }
        let separate_colour_plane_flag = if chroma_format_idc == 3 {
            r.read_bit()?
        } else {
            false
        };

        let pic_width_in_luma_samples = r.read_ue()?;
        if pic_width_in_luma_samples == 0 || pic_width_in_luma_samples > MAX_PIC_DIMENSION_SAMPLES {
            return Err(ParserErrorH265::OutOfRange {
                field: "pic_width_in_luma_samples",
                value: i64::from(pic_width_in_luma_samples),
                min: 1,
                max: i64::from(MAX_PIC_DIMENSION_SAMPLES),
            });
        }
        let pic_height_in_luma_samples = r.read_ue()?;
        if pic_height_in_luma_samples == 0 || pic_height_in_luma_samples > MAX_PIC_DIMENSION_SAMPLES
        {
            return Err(ParserErrorH265::OutOfRange {
                field: "pic_height_in_luma_samples",
                value: i64::from(pic_height_in_luma_samples),
                min: 1,
                max: i64::from(MAX_PIC_DIMENSION_SAMPLES),
            });
        }

        let conformance_window_flag = r.read_bit()?;
        let conformance_window = if conformance_window_flag {
            let left_offset = r.read_ue()?;
            let right_offset = r.read_ue()?;
            let top_offset = r.read_ue()?;
            let bottom_offset = r.read_ue()?;

            let (sub_width_c, sub_height_c) =
                chroma_subsampling_factors(chroma_format_idc as u8, separate_colour_plane_flag);
            let crop_w = left_offset
                .checked_add(right_offset)
                .and_then(|s| s.checked_mul(sub_width_c));
            let crop_h = top_offset
                .checked_add(bottom_offset)
                .and_then(|s| s.checked_mul(sub_height_c));
            if crop_w.is_none_or(|w| w >= pic_width_in_luma_samples)
                || crop_h.is_none_or(|h| h >= pic_height_in_luma_samples)
            {
                return Err(ParserErrorH265::InvalidSps(
                    "conformance window exceeds picture dimensions",
                ));
            }

            Some(ConformanceWindow {
                left_offset,
                right_offset,
                top_offset,
                bottom_offset,
            })
        } else {
            None
        };

        let bit_depth_luma_minus8 = r.read_ue()?;
        if bit_depth_luma_minus8 > 8 {
            return Err(ParserErrorH265::OutOfRange {
                field: "bit_depth_luma_minus8",
                value: i64::from(bit_depth_luma_minus8),
                min: 0,
                max: 8,
            });
        }
        let bit_depth_chroma_minus8 = r.read_ue()?;
        if bit_depth_chroma_minus8 > 8 {
            return Err(ParserErrorH265::OutOfRange {
                field: "bit_depth_chroma_minus8",
                value: i64::from(bit_depth_chroma_minus8),
                min: 0,
                max: 8,
            });
        }

        let log2_max_pic_order_cnt_lsb_minus4 = r.read_ue()?;
        if log2_max_pic_order_cnt_lsb_minus4 > 12 {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_max_pic_order_cnt_lsb_minus4",
                value: i64::from(log2_max_pic_order_cnt_lsb_minus4),
                min: 0,
                max: 12,
            });
        }

        let sub_layer_ordering_info =
            SubLayerOrderingInfo::parse(&mut r, sps_max_sub_layers_minus1)?;

        let log2_min_luma_coding_block_size_minus3 = r.read_ue()?;
        if log2_min_luma_coding_block_size_minus3 > 3 {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_min_luma_coding_block_size_minus3",
                value: i64::from(log2_min_luma_coding_block_size_minus3),
                min: 0,
                max: 3,
            });
        }
        let min_cb_log2_size_y = log2_min_luma_coding_block_size_minus3 + 3;
        let min_cb_size_y = 1u32 << min_cb_log2_size_y;
        if pic_width_in_luma_samples % min_cb_size_y != 0
            || pic_height_in_luma_samples % min_cb_size_y != 0
        {
            return Err(ParserErrorH265::InvalidSps(
                "picture dimensions must be multiples of MinCbSizeY",
            ));
        }

        let log2_diff_max_min_luma_coding_block_size = r.read_ue()?;
        let max_diff_cb = 6 - min_cb_log2_size_y;
        if log2_diff_max_min_luma_coding_block_size > max_diff_cb {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_diff_max_min_luma_coding_block_size",
                value: i64::from(log2_diff_max_min_luma_coding_block_size),
                min: 0,
                max: i64::from(max_diff_cb),
            });
        }
        let ctb_log2_size_y = min_cb_log2_size_y + log2_diff_max_min_luma_coding_block_size;

        let log2_min_luma_transform_block_size_minus2 = r.read_ue()?;
        let max_min_tb_minus2 = min_cb_log2_size_y - 3;
        if log2_min_luma_transform_block_size_minus2 > max_min_tb_minus2 {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_min_luma_transform_block_size_minus2",
                value: i64::from(log2_min_luma_transform_block_size_minus2),
                min: 0,
                max: i64::from(max_min_tb_minus2),
            });
        }
        let min_tb_log2_size_y = log2_min_luma_transform_block_size_minus2 + 2;

        let log2_diff_max_min_luma_transform_block_size = r.read_ue()?;
        let max_tb_limit = ctb_log2_size_y.min(5);
        let max_diff_tb = max_tb_limit - min_tb_log2_size_y;
        if log2_diff_max_min_luma_transform_block_size > max_diff_tb {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_diff_max_min_luma_transform_block_size",
                value: i64::from(log2_diff_max_min_luma_transform_block_size),
                min: 0,
                max: i64::from(max_diff_tb),
            });
        }

        let max_depth = ctb_log2_size_y - min_tb_log2_size_y;
        let max_transform_hierarchy_depth_inter = r.read_ue()?;
        if max_transform_hierarchy_depth_inter > max_depth {
            return Err(ParserErrorH265::OutOfRange {
                field: "max_transform_hierarchy_depth_inter",
                value: i64::from(max_transform_hierarchy_depth_inter),
                min: 0,
                max: i64::from(max_depth),
            });
        }
        let max_transform_hierarchy_depth_intra = r.read_ue()?;
        if max_transform_hierarchy_depth_intra > max_depth {
            return Err(ParserErrorH265::OutOfRange {
                field: "max_transform_hierarchy_depth_intra",
                value: i64::from(max_transform_hierarchy_depth_intra),
                min: 0,
                max: i64::from(max_depth),
            });
        }

        let scaling_list_enabled_flag = r.read_bit()?;
        let (sps_scaling_list_data_present_flag, scaling_lists) = if scaling_list_enabled_flag {
            let present = r.read_bit()?;
            let lists = if present {
                Some(ScalingLists::parse(&mut r)?)
            } else {
                None
            };
            (present, lists)
        } else {
            (false, None)
        };

        let amp_enabled_flag = r.read_bit()?;
        let sample_adaptive_offset_enabled_flag = r.read_bit()?;

        let pcm_enabled_flag = r.read_bit()?;
        let pcm = if pcm_enabled_flag {
            let pcm_luma = r.read_bits(4)? as u8;
            if pcm_luma > bit_depth_luma_minus8 as u8 + 7 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "pcm_sample_bit_depth_luma_minus1",
                    value: i64::from(pcm_luma),
                    min: 0,
                    max: i64::from(bit_depth_luma_minus8 + 7),
                });
            }
            let pcm_chroma = r.read_bits(4)? as u8;
            if chroma_format_idc != 0 && pcm_chroma > bit_depth_chroma_minus8 as u8 + 7 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "pcm_sample_bit_depth_chroma_minus1",
                    value: i64::from(pcm_chroma),
                    min: 0,
                    max: i64::from(bit_depth_chroma_minus8 + 7),
                });
            }

            let min_pcm_minus3 = r.read_ue()?;
            let min_pcm_log2 = min_pcm_minus3.saturating_add(3);
            let min_pcm_low = min_cb_log2_size_y.min(5);
            let max_pcm_high = ctb_log2_size_y.min(5);
            if min_pcm_log2 < min_pcm_low || min_pcm_log2 > max_pcm_high {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_min_pcm_luma_coding_block_size_minus3",
                    value: i64::from(min_pcm_minus3),
                    min: i64::from(min_pcm_low - 3),
                    max: i64::from(max_pcm_high - 3),
                });
            }

            let diff_pcm = r.read_ue()?;
            let max_diff_pcm = max_pcm_high - min_pcm_log2;
            if diff_pcm > max_diff_pcm {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_diff_max_min_pcm_luma_coding_block_size",
                    value: i64::from(diff_pcm),
                    min: 0,
                    max: i64::from(max_diff_pcm),
                });
            }
            let pcm_loop_filter_disabled_flag = r.read_bit()?;

            Some(PcmParams {
                pcm_sample_bit_depth_luma_minus1: pcm_luma,
                pcm_sample_bit_depth_chroma_minus1: pcm_chroma,
                log2_min_pcm_luma_coding_block_size_minus3: min_pcm_minus3 as u8,
                log2_diff_max_min_pcm_luma_coding_block_size: diff_pcm as u8,
                pcm_loop_filter_disabled_flag,
            })
        } else {
            None
        };

        let num_short_term_ref_pic_sets = r.read_ue()? as usize;
        if num_short_term_ref_pic_sets > MAX_SHORT_TERM_REF_PIC_SETS {
            return Err(ParserErrorH265::OutOfRange {
                field: "num_short_term_ref_pic_sets",
                value: num_short_term_ref_pic_sets as i64,
                min: 0,
                max: MAX_SHORT_TERM_REF_PIC_SETS as i64,
            });
        }

        let max_dpb_minus1 = usize::from(
            sub_layer_ordering_info.max_dec_pic_buffering_minus1
                [usize::from(sps_max_sub_layers_minus1)],
        );
        let mut short_term_ref_pic_sets = Vec::with_capacity(num_short_term_ref_pic_sets);
        for i in 0..num_short_term_ref_pic_sets {
            let rps = ShortTermRefPicSet::parse(
                &mut r,
                i,
                num_short_term_ref_pic_sets,
                &short_term_ref_pic_sets,
                max_dpb_minus1,
            )?;
            short_term_ref_pic_sets.push(rps);
        }

        let long_term_ref_pics_present_flag = r.read_bit()?;
        let long_term_ref_pics = if long_term_ref_pics_present_flag {
            let count = r.read_ue()? as usize;
            if count > MAX_LONG_TERM_REF_PIC_SETS_SPS {
                return Err(ParserErrorH265::OutOfRange {
                    field: "num_long_term_ref_pics_sps",
                    value: count as i64,
                    min: 0,
                    max: MAX_LONG_TERM_REF_PIC_SETS_SPS as i64,
                });
            }
            let poc_lsb_bits = (log2_max_pic_order_cnt_lsb_minus4 + 4) as u8;
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let poc_lsb = r.read_bits(poc_lsb_bits)? as u16;
                let used_by_curr_pic = r.read_bit()?;
                entries.push(LongTermRefPicSps {
                    poc_lsb,
                    used_by_curr_pic,
                });
            }
            entries
        } else {
            Vec::new()
        };

        let sps_temporal_mvp_enabled_flag = r.read_bit()?;
        let strong_intra_smoothing_enabled_flag = r.read_bit()?;

        let vui_parameters_present_flag = r.read_bit()?;
        let vui = if vui_parameters_present_flag {
            Some(VuiParameters::parse(&mut r, sps_max_sub_layers_minus1)?)
        } else {
            None
        };

        let sps_extension_present_flag = r.read_bit()?;
        let mut sps_range_extension_flag = false;
        let mut sps_multilayer_extension_flag = false;
        let mut sps_3d_extension_flag = false;
        let mut sps_scc_extension_flag = false;
        let mut sps_extension_4bits = 0u8;

        if sps_extension_present_flag {
            sps_range_extension_flag = r.read_bit()?;
            sps_multilayer_extension_flag = r.read_bit()?;
            sps_3d_extension_flag = r.read_bit()?;
            sps_scc_extension_flag = r.read_bit()?;
            sps_extension_4bits = r.read_bits(4)? as u8;
        }

        let sps_range_extension = if sps_range_extension_flag {
            Some(SpsRangeExtension {
                transform_skip_rotation_enabled_flag: r.read_bit()?,
                transform_skip_context_enabled_flag: r.read_bit()?,
                implicit_rdpcm_enabled_flag: r.read_bit()?,
                explicit_rdpcm_enabled_flag: r.read_bit()?,
                extended_precision_processing_flag: r.read_bit()?,
                intra_smoothing_disabled_flag: r.read_bit()?,
                high_precision_offsets_enabled_flag: r.read_bit()?,
                persistent_rice_adaptation_enabled_flag: r.read_bit()?,
                cabac_bypass_alignment_enabled_flag: r.read_bit()?,
            })
        } else {
            None
        };

        let has_unparsed_extensions = sps_multilayer_extension_flag
            || sps_3d_extension_flag
            || sps_scc_extension_flag
            || sps_extension_4bits != 0;
        if !has_unparsed_extensions {
            r.read_rbsp_trailing_bits()?;
        }

        Ok(Self {
            sps_video_parameter_set_id,
            sps_max_sub_layers_minus1,
            sps_temporal_id_nesting_flag,
            profile_tier_level,
            sps_seq_parameter_set_id: sps_seq_parameter_set_id as u8,
            chroma_format_idc: chroma_format_idc as u8,
            separate_colour_plane_flag,
            pic_width_in_luma_samples,
            pic_height_in_luma_samples,
            conformance_window,
            bit_depth_luma_minus8: bit_depth_luma_minus8 as u8,
            bit_depth_chroma_minus8: bit_depth_chroma_minus8 as u8,
            log2_max_pic_order_cnt_lsb_minus4: log2_max_pic_order_cnt_lsb_minus4 as u8,
            sub_layer_ordering_info,
            log2_min_luma_coding_block_size_minus3: log2_min_luma_coding_block_size_minus3 as u8,
            log2_diff_max_min_luma_coding_block_size: log2_diff_max_min_luma_coding_block_size
                as u8,
            log2_min_luma_transform_block_size_minus2: log2_min_luma_transform_block_size_minus2
                as u8,
            log2_diff_max_min_luma_transform_block_size: log2_diff_max_min_luma_transform_block_size
                as u8,
            max_transform_hierarchy_depth_inter: max_transform_hierarchy_depth_inter as u8,
            max_transform_hierarchy_depth_intra: max_transform_hierarchy_depth_intra as u8,
            scaling_list_enabled_flag,
            sps_scaling_list_data_present_flag,
            scaling_lists,
            amp_enabled_flag,
            sample_adaptive_offset_enabled_flag,
            pcm,
            short_term_ref_pic_sets,
            long_term_ref_pics_present_flag,
            long_term_ref_pics,
            sps_temporal_mvp_enabled_flag,
            strong_intra_smoothing_enabled_flag,
            vui,
            sps_extension_present_flag,
            sps_range_extension,
            sps_multilayer_extension_flag,
            sps_3d_extension_flag,
            sps_scc_extension_flag,
            sps_extension_4bits,
        })
    }

    /// Luma bit depth (`BitDepthY = 8 + bit_depth_luma_minus8`).
    #[inline]
    pub(crate) fn bit_depth_luma(&self) -> u8 {
        self.bit_depth_luma_minus8 + 8
    }

    /// Chroma bit depth (`BitDepthC = 8 + bit_depth_chroma_minus8`).
    #[inline]
    pub(crate) fn bit_depth_chroma(&self) -> u8 {
        self.bit_depth_chroma_minus8 + 8
    }

    /// `ChromaArrayType` (ITU-T H.265 §7.4.3.2.1).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn chroma_array_type(&self) -> u8 {
        if self.separate_colour_plane_flag {
            0
        } else {
            self.chroma_format_idc
        }
    }

    /// `MinCbLog2SizeY = log2_min_luma_coding_block_size_minus3 + 3`.
    #[inline]
    pub(crate) fn min_cb_log2_size_y(&self) -> u8 {
        self.log2_min_luma_coding_block_size_minus3 + 3
    }

    /// `CtbLog2SizeY = MinCbLog2SizeY + log2_diff_max_min_luma_coding_block_size`.
    #[inline]
    pub(crate) fn ctb_log2_size_y(&self) -> u8 {
        self.min_cb_log2_size_y() + self.log2_diff_max_min_luma_coding_block_size
    }

    /// `CtbSizeY = 1 << CtbLog2SizeY`.
    #[inline]
    pub(crate) fn ctb_size_y(&self) -> u32 {
        1u32 << self.ctb_log2_size_y()
    }

    /// `PicWidthInCtbsY = Ceil(pic_width_in_luma_samples / CtbSizeY)`.
    #[inline]
    pub(crate) fn pic_width_in_ctbs_y(&self) -> u32 {
        self.pic_width_in_luma_samples.div_ceil(self.ctb_size_y())
    }

    /// `PicHeightInCtbsY = Ceil(pic_height_in_luma_samples / CtbSizeY)`.
    #[inline]
    pub(crate) fn pic_height_in_ctbs_y(&self) -> u32 {
        self.pic_height_in_luma_samples.div_ceil(self.ctb_size_y())
    }

    /// `PicSizeInCtbsY = PicWidthInCtbsY * PicHeightInCtbsY`.
    #[inline]
    pub(crate) fn pic_size_in_ctbs_y(&self) -> u32 {
        self.pic_width_in_ctbs_y() * self.pic_height_in_ctbs_y()
    }

    /// Bit width of `slice_segment_address` (`Ceil(Log2(PicSizeInCtbsY))`).
    #[inline]
    pub(crate) fn slice_segment_address_bits(&self) -> u8 {
        ceil_log2(self.pic_size_in_ctbs_y())
    }

    /// `MaxPicOrderCntLsb = 1 << (log2_max_pic_order_cnt_lsb_minus4 + 4)`.
    #[inline]
    pub(crate) fn max_pic_order_cnt_lsb(&self) -> i32 {
        1i32 << (self.log2_max_pic_order_cnt_lsb_minus4 + 4)
    }

    /// `sps_max_dec_pic_buffering_minus1[sps_max_sub_layers_minus1]`.
    #[inline]
    pub(crate) fn max_dec_pic_buffering_minus1_max(&self) -> usize {
        usize::from(
            self.sub_layer_ordering_info.max_dec_pic_buffering_minus1
                [usize::from(self.sps_max_sub_layers_minus1)],
        )
    }

    /// Display dimensions after applying the conformance cropping window.
    pub(crate) fn cropped_dimensions(&self) -> (u32, u32) {
        let Some(win) = self.conformance_window else {
            return (
                self.pic_width_in_luma_samples,
                self.pic_height_in_luma_samples,
            );
        };
        let (sub_width_c, sub_height_c) =
            chroma_subsampling_factors(self.chroma_format_idc, self.separate_colour_plane_flag);
        let width =
            self.pic_width_in_luma_samples - sub_width_c * (win.left_offset + win.right_offset);
        let height =
            self.pic_height_in_luma_samples - sub_height_c * (win.top_offset + win.bottom_offset);
        (width, height)
    }

    /// Effective scaling lists for this SPS (`None` when scaling lists are
    /// disabled; default lists when enabled without explicit SPS data).
    pub(crate) fn effective_scaling_lists(&self) -> Option<ScalingLists> {
        if !self.scaling_list_enabled_flag {
            None
        } else {
            Some(
                self.scaling_lists
                    .clone()
                    .unwrap_or_else(ScalingLists::default_lists),
            )
        }
    }
}

/// Returns `(SubWidthC, SubHeightC)` for conformance window offset units
/// (ITU-T H.265 Table 6-1).
fn chroma_subsampling_factors(
    chroma_format_idc: u8,
    separate_colour_plane_flag: bool,
) -> (u32, u32) {
    if separate_colour_plane_flag {
        return (1, 1);
    }
    match chroma_format_idc {
        1 => (2, 2), // 4:2:0
        2 => (2, 1), // 4:2:2
        _ => (1, 1), // Monochrome (0) or 4:4:4 (3)
    }
}

fn read_ue_u16(r: &mut BitReader<'_>, field: &'static str) -> Result<u16, ParserErrorH265> {
    let v = r.read_ue()?;
    u16::try_from(v).map_err(|_| ParserErrorH265::OutOfRange {
        field,
        value: i64::from(v),
        min: 0,
        max: i64::from(u16::MAX),
    })
}
