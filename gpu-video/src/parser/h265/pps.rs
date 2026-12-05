use super::{ParserErrorH265, bitstream::BitReader, common::ScalingLists};

/// Maximum `num_tile_columns_minus1` per ITU-T H.265 Table A.4 Level 6.2
/// (`MaxTileCols = 20`) and Vulkan's `StdVideoH265PictureParameterSet::column_width_minus1[19]`.
pub(crate) const MAX_TILE_COLUMNS_MINUS1: u32 = 19;

/// Maximum `num_tile_rows_minus1` per ITU-T H.265 Table A.4 Level 6.2
/// (`MaxTileRows = 22`) and Vulkan's `StdVideoH265PictureParameterSet::row_height_minus1[21]`.
pub(crate) const MAX_TILE_ROWS_MINUS1: u32 = 21;

/// Maximum `num_extra_slice_header_bits` in ITU-T H.265 §7.4.3.3.1.
pub(crate) const MAX_EXTRA_SLICE_HEADER_BITS: u8 = 2;

/// Tile configuration signaled in a PPS when `tiles_enabled_flag == 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TileParams {
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub uniform_spacing_flag: bool,
    /// `column_width_minus1[0..num_tile_columns_minus1]` when `!uniform_spacing_flag`.
    pub column_width_minus1: Vec<u16>,
    /// `row_height_minus1[0..num_tile_rows_minus1]` when `!uniform_spacing_flag`.
    pub row_height_minus1: Vec<u16>,
    pub loop_filter_across_tiles_enabled_flag: bool,
}

impl Default for TileParams {
    fn default() -> Self {
        // Per ITU-T H.265 §7.4.3.3.1: when tiles_enabled_flag == 0,
        // uniform_spacing_flag and loop_filter_across_tiles_enabled_flag are inferred to be 1.
        Self {
            num_tile_columns_minus1: 0,
            num_tile_rows_minus1: 0,
            uniform_spacing_flag: true,
            column_width_minus1: Vec::new(),
            row_height_minus1: Vec::new(),
            loop_filter_across_tiles_enabled_flag: true,
        }
    }
}

/// `pps_range_extension()` syntax fields (ITU-T H.265 §7.3.2.3.2), matching
/// Vulkan's `StdVideoH265PictureParameterSet`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PpsRangeExtension {
    pub log2_max_transform_skip_block_size_minus2: u8,
    pub cross_component_prediction_enabled_flag: bool,
    pub chroma_qp_offset_list_enabled_flag: bool,
    pub diff_cu_chroma_qp_offset_depth: u8,
    pub chroma_qp_offset_list_len_minus1: u8,
    pub cb_qp_offset_list: [i8; 6],
    pub cr_qp_offset_list: [i8; 6],
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
}

/// Parsed HEVC Picture Parameter Set (ITU-T H.265 §7.3.2.3.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Pps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: bool,
    pub output_flag_present_flag: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: bool,
    pub cabac_init_present_flag: bool,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: bool,
    pub transform_skip_enabled_flag: bool,
    pub cu_qp_delta_enabled_flag: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_flag: bool,
    pub transquant_bypass_enabled_flag: bool,
    pub tiles_enabled_flag: bool,
    pub entropy_coding_sync_enabled_flag: bool,
    pub tiles: TileParams,
    pub pps_loop_filter_across_slices_enabled_flag: bool,
    pub deblocking_filter_control_present_flag: bool,
    pub deblocking_filter_override_enabled_flag: bool,
    pub pps_deblocking_filter_disabled_flag: bool,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub pps_scaling_list_data_present_flag: bool,
    pub scaling_lists: Option<ScalingLists>,
    pub lists_modification_present_flag: bool,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: bool,
    pub pps_extension_present_flag: bool,
    pub pps_range_extension: Option<PpsRangeExtension>,
    pub pps_multilayer_extension_flag: bool,
    pub pps_3d_extension_flag: bool,
    pub pps_scc_extension_flag: bool,
    pub pps_extension_4bits: u8,
}

impl Pps {
    /// Parses a PPS from an extracted RBSP slice (starting immediately after
    /// the 2-byte HEVC NAL unit header).
    pub(crate) fn parse(rbsp: &[u8]) -> Result<Self, ParserErrorH265> {
        let mut r = BitReader::new(rbsp);

        let pps_pic_parameter_set_id = r.read_ue()?;
        if pps_pic_parameter_set_id > 63 {
            return Err(ParserErrorH265::OutOfRange {
                field: "pps_pic_parameter_set_id",
                value: i64::from(pps_pic_parameter_set_id),
                min: 0,
                max: 63,
            });
        }

        let pps_seq_parameter_set_id = r.read_ue()?;
        if pps_seq_parameter_set_id > 15 {
            return Err(ParserErrorH265::OutOfRange {
                field: "pps_seq_parameter_set_id",
                value: i64::from(pps_seq_parameter_set_id),
                min: 0,
                max: 15,
            });
        }

        let dependent_slice_segments_enabled_flag = r.read_bit()?;
        let output_flag_present_flag = r.read_bit()?;
        let num_extra_slice_header_bits = r.read_bits(3)? as u8;
        if num_extra_slice_header_bits > MAX_EXTRA_SLICE_HEADER_BITS {
            return Err(ParserErrorH265::OutOfRange {
                field: "num_extra_slice_header_bits",
                value: i64::from(num_extra_slice_header_bits),
                min: 0,
                max: i64::from(MAX_EXTRA_SLICE_HEADER_BITS),
            });
        }

        let sign_data_hiding_enabled_flag = r.read_bit()?;
        let cabac_init_present_flag = r.read_bit()?;

        let num_ref_idx_l0_default_active_minus1 = r.read_ue()?;
        if num_ref_idx_l0_default_active_minus1 > 14 {
            return Err(ParserErrorH265::OutOfRange {
                field: "num_ref_idx_l0_default_active_minus1",
                value: i64::from(num_ref_idx_l0_default_active_minus1),
                min: 0,
                max: 14,
            });
        }
        let num_ref_idx_l1_default_active_minus1 = r.read_ue()?;
        if num_ref_idx_l1_default_active_minus1 > 14 {
            return Err(ParserErrorH265::OutOfRange {
                field: "num_ref_idx_l1_default_active_minus1",
                value: i64::from(num_ref_idx_l1_default_active_minus1),
                min: 0,
                max: 14,
            });
        }

        let init_qp_minus26 = r.read_se()?;
        if !(-74..=25).contains(&init_qp_minus26) {
            return Err(ParserErrorH265::OutOfRange {
                field: "init_qp_minus26",
                value: i64::from(init_qp_minus26),
                min: -74,
                max: 25,
            });
        }

        let constrained_intra_pred_flag = r.read_bit()?;
        let transform_skip_enabled_flag = r.read_bit()?;
        let cu_qp_delta_enabled_flag = r.read_bit()?;
        let diff_cu_qp_delta_depth = if cu_qp_delta_enabled_flag {
            let v = r.read_ue()?;
            if v > 3 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "diff_cu_qp_delta_depth",
                    value: i64::from(v),
                    min: 0,
                    max: 3,
                });
            }
            v as u8
        } else {
            0
        };

        let pps_cb_qp_offset = read_se_range(&mut r, "pps_cb_qp_offset", -12, 12)?;
        let pps_cr_qp_offset = read_se_range(&mut r, "pps_cr_qp_offset", -12, 12)?;
        let pps_slice_chroma_qp_offsets_present_flag = r.read_bit()?;
        let weighted_pred_flag = r.read_bit()?;
        let weighted_bipred_flag = r.read_bit()?;
        let transquant_bypass_enabled_flag = r.read_bit()?;
        let tiles_enabled_flag = r.read_bit()?;
        let entropy_coding_sync_enabled_flag = r.read_bit()?;

        let tiles = if tiles_enabled_flag {
            let num_tile_columns_minus1 = r.read_ue()?;
            if num_tile_columns_minus1 > MAX_TILE_COLUMNS_MINUS1 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "num_tile_columns_minus1",
                    value: i64::from(num_tile_columns_minus1),
                    min: 0,
                    max: i64::from(MAX_TILE_COLUMNS_MINUS1),
                });
            }
            let num_tile_rows_minus1 = r.read_ue()?;
            if num_tile_rows_minus1 > MAX_TILE_ROWS_MINUS1 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "num_tile_rows_minus1",
                    value: i64::from(num_tile_rows_minus1),
                    min: 0,
                    max: i64::from(MAX_TILE_ROWS_MINUS1),
                });
            }
            let uniform_spacing_flag = r.read_bit()?;

            let mut column_width_minus1 = Vec::new();
            let mut row_height_minus1 = Vec::new();
            if !uniform_spacing_flag {
                column_width_minus1.reserve(num_tile_columns_minus1 as usize);
                for _ in 0..num_tile_columns_minus1 {
                    let w = r.read_ue()?;
                    let w = u16::try_from(w).map_err(|_| ParserErrorH265::OutOfRange {
                        field: "column_width_minus1",
                        value: i64::from(w),
                        min: 0,
                        max: i64::from(u16::MAX),
                    })?;
                    column_width_minus1.push(w);
                }
                row_height_minus1.reserve(num_tile_rows_minus1 as usize);
                for _ in 0..num_tile_rows_minus1 {
                    let h = r.read_ue()?;
                    let h = u16::try_from(h).map_err(|_| ParserErrorH265::OutOfRange {
                        field: "row_height_minus1",
                        value: i64::from(h),
                        min: 0,
                        max: i64::from(u16::MAX),
                    })?;
                    row_height_minus1.push(h);
                }
            }

            let loop_filter_across_tiles_enabled_flag = r.read_bit()?;
            TileParams {
                num_tile_columns_minus1: num_tile_columns_minus1 as u8,
                num_tile_rows_minus1: num_tile_rows_minus1 as u8,
                uniform_spacing_flag,
                column_width_minus1,
                row_height_minus1,
                loop_filter_across_tiles_enabled_flag,
            }
        } else {
            TileParams::default()
        };

        let pps_loop_filter_across_slices_enabled_flag = r.read_bit()?;
        let deblocking_filter_control_present_flag = r.read_bit()?;
        let mut deblocking_filter_override_enabled_flag = false;
        let mut pps_deblocking_filter_disabled_flag = false;
        let mut pps_beta_offset_div2 = 0i8;
        let mut pps_tc_offset_div2 = 0i8;

        if deblocking_filter_control_present_flag {
            deblocking_filter_override_enabled_flag = r.read_bit()?;
            pps_deblocking_filter_disabled_flag = r.read_bit()?;
            if !pps_deblocking_filter_disabled_flag {
                pps_beta_offset_div2 = read_se_range(&mut r, "pps_beta_offset_div2", -6, 6)?;
                pps_tc_offset_div2 = read_se_range(&mut r, "pps_tc_offset_div2", -6, 6)?;
            }
        }

        let pps_scaling_list_data_present_flag = r.read_bit()?;
        let scaling_lists = if pps_scaling_list_data_present_flag {
            Some(ScalingLists::parse(&mut r)?)
        } else {
            None
        };

        let lists_modification_present_flag = r.read_bit()?;
        let log2_parallel_merge_level_minus2 = r.read_ue()?;
        if log2_parallel_merge_level_minus2 > 4 {
            return Err(ParserErrorH265::OutOfRange {
                field: "log2_parallel_merge_level_minus2",
                value: i64::from(log2_parallel_merge_level_minus2),
                min: 0,
                max: 4,
            });
        }
        let slice_segment_header_extension_present_flag = r.read_bit()?;

        let pps_extension_present_flag = r.read_bit()?;
        let mut pps_range_extension_flag = false;
        let mut pps_multilayer_extension_flag = false;
        let mut pps_3d_extension_flag = false;
        let mut pps_scc_extension_flag = false;
        let mut pps_extension_4bits = 0u8;

        if pps_extension_present_flag {
            pps_range_extension_flag = r.read_bit()?;
            pps_multilayer_extension_flag = r.read_bit()?;
            pps_3d_extension_flag = r.read_bit()?;
            pps_scc_extension_flag = r.read_bit()?;
            pps_extension_4bits = r.read_bits(4)? as u8;
        }

        let pps_range_extension = if pps_range_extension_flag {
            let log2_max_transform_skip_block_size_minus2 = if transform_skip_enabled_flag {
                let v = r.read_ue()?;
                if v > 3 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "log2_max_transform_skip_block_size_minus2",
                        value: i64::from(v),
                        min: 0,
                        max: 3,
                    });
                }
                v as u8
            } else {
                0
            };

            let cross_component_prediction_enabled_flag = r.read_bit()?;
            let chroma_qp_offset_list_enabled_flag = r.read_bit()?;

            let mut diff_cu_chroma_qp_offset_depth = 0u8;
            let mut chroma_qp_offset_list_len_minus1 = 0u8;
            let mut cb_qp_offset_list = [0i8; 6];
            let mut cr_qp_offset_list = [0i8; 6];

            if chroma_qp_offset_list_enabled_flag {
                let depth = r.read_ue()?;
                if depth > 3 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "diff_cu_chroma_qp_offset_depth",
                        value: i64::from(depth),
                        min: 0,
                        max: 3,
                    });
                }
                diff_cu_chroma_qp_offset_depth = depth as u8;

                let list_len_minus1 = r.read_ue()?;
                if list_len_minus1 > 5 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "chroma_qp_offset_list_len_minus1",
                        value: i64::from(list_len_minus1),
                        min: 0,
                        max: 5,
                    });
                }
                chroma_qp_offset_list_len_minus1 = list_len_minus1 as u8;

                for i in 0..=list_len_minus1 as usize {
                    cb_qp_offset_list[i] = read_se_range(&mut r, "cb_qp_offset_list", -12, 12)?;
                    cr_qp_offset_list[i] = read_se_range(&mut r, "cr_qp_offset_list", -12, 12)?;
                }
            }

            let sao_luma = r.read_ue()?;
            if sao_luma > 6 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_sao_offset_scale_luma",
                    value: i64::from(sao_luma),
                    min: 0,
                    max: 6,
                });
            }
            let sao_chroma = r.read_ue()?;
            if sao_chroma > 6 {
                return Err(ParserErrorH265::OutOfRange {
                    field: "log2_sao_offset_scale_chroma",
                    value: i64::from(sao_chroma),
                    min: 0,
                    max: 6,
                });
            }

            Some(PpsRangeExtension {
                log2_max_transform_skip_block_size_minus2,
                cross_component_prediction_enabled_flag,
                chroma_qp_offset_list_enabled_flag,
                diff_cu_chroma_qp_offset_depth,
                chroma_qp_offset_list_len_minus1,
                cb_qp_offset_list,
                cr_qp_offset_list,
                log2_sao_offset_scale_luma: sao_luma as u8,
                log2_sao_offset_scale_chroma: sao_chroma as u8,
            })
        } else {
            None
        };

        let has_unparsed_extensions = pps_multilayer_extension_flag
            || pps_3d_extension_flag
            || pps_scc_extension_flag
            || pps_extension_4bits != 0;
        if !has_unparsed_extensions {
            r.read_rbsp_trailing_bits()?;
        }

        Ok(Self {
            pps_pic_parameter_set_id: pps_pic_parameter_set_id as u8,
            pps_seq_parameter_set_id: pps_seq_parameter_set_id as u8,
            dependent_slice_segments_enabled_flag,
            output_flag_present_flag,
            num_extra_slice_header_bits,
            sign_data_hiding_enabled_flag,
            cabac_init_present_flag,
            num_ref_idx_l0_default_active_minus1: num_ref_idx_l0_default_active_minus1 as u8,
            num_ref_idx_l1_default_active_minus1: num_ref_idx_l1_default_active_minus1 as u8,
            init_qp_minus26: init_qp_minus26 as i8,
            constrained_intra_pred_flag,
            transform_skip_enabled_flag,
            cu_qp_delta_enabled_flag,
            diff_cu_qp_delta_depth,
            pps_cb_qp_offset,
            pps_cr_qp_offset,
            pps_slice_chroma_qp_offsets_present_flag,
            weighted_pred_flag,
            weighted_bipred_flag,
            transquant_bypass_enabled_flag,
            tiles_enabled_flag,
            entropy_coding_sync_enabled_flag,
            tiles,
            pps_loop_filter_across_slices_enabled_flag,
            deblocking_filter_control_present_flag,
            deblocking_filter_override_enabled_flag,
            pps_deblocking_filter_disabled_flag,
            pps_beta_offset_div2,
            pps_tc_offset_div2,
            pps_scaling_list_data_present_flag,
            scaling_lists,
            lists_modification_present_flag,
            log2_parallel_merge_level_minus2: log2_parallel_merge_level_minus2 as u8,
            slice_segment_header_extension_present_flag,
            pps_extension_present_flag,
            pps_range_extension,
            pps_multilayer_extension_flag,
            pps_3d_extension_flag,
            pps_scc_extension_flag,
            pps_extension_4bits,
        })
    }
}

fn read_se_range(
    r: &mut BitReader<'_>,
    field: &'static str,
    min: i8,
    max: i8,
) -> Result<i8, ParserErrorH265> {
    let v = r.read_se()?;
    if v < i32::from(min) || v > i32::from(max) {
        return Err(ParserErrorH265::OutOfRange {
            field,
            value: i64::from(v),
            min: i64::from(min),
            max: i64::from(max),
        });
    }
    Ok(v as i8)
}
