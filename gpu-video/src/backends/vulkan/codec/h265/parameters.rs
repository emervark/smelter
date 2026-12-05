use ash::vk;

use crate::{
    backends::vulkan::{
        codec::h265::H265Codec, vulkan_decoder::VulkanDecoderError,
        vulkan_encoder::FullEncoderParameters, wrappers::ProfileInfo,
    },
    device::{CodecColorDescription, ColorRange},
    parser::h265::{
        common::{ProfileTierLevel, ScalingLists, ShortTermRefPicSet, SubLayerOrderingInfo},
        pps::Pps,
        sps::{LongTermRefPicSps, Sps, VuiParameters},
        vps::Vps,
    },
};

pub(crate) struct VkH265VideoParameterSet {
    pub(crate) vps: vk::native::StdVideoH265VideoParameterSet,
    _profile_tier_level: Box<vk::native::StdVideoH265ProfileTierLevel>,
    _dec_pic_buf_mgr: Box<vk::native::StdVideoH265DecPicBufMgr>,
}

unsafe impl Send for VkH265VideoParameterSet {}
unsafe impl Sync for VkH265VideoParameterSet {}

fn profile_tier_level(
    params: &FullEncoderParameters<H265Codec>,
) -> vk::native::StdVideoH265ProfileTierLevel {
    vk::native::StdVideoH265ProfileTierLevel {
        flags: vk::native::StdVideoH265ProfileTierLevelFlags {
            _bitfield_align_1: [],
            _bitfield_1: vk::native::StdVideoH265ProfileTierLevelFlags::new_bitfield_1(
                1, 1, 0, 1, 1,
            ),
            __bindgen_padding_0: [0; 3],
        },
        general_profile_idc: params.profile.to_profile_idc(),
        general_level_idc: vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
    }
}

fn dec_pic_buf_mgr(
    params: &FullEncoderParameters<H265Codec>,
) -> vk::native::StdVideoH265DecPicBufMgr {
    let mut dec_pic_buf_mgr = vk::native::StdVideoH265DecPicBufMgr {
        max_num_reorder_pics: [0; 7],
        max_dec_pic_buffering_minus1: [0; 7],
        max_latency_increase_plus1: [0; 7],
    };
    dec_pic_buf_mgr.max_dec_pic_buffering_minus1[0] = params.max_references.get() as u8;
    dec_pic_buf_mgr.max_latency_increase_plus1[0] = 1;
    dec_pic_buf_mgr.max_num_reorder_pics[0] = 0;

    dec_pic_buf_mgr
}

fn vui(
    params: &FullEncoderParameters<H265Codec>,
) -> vk::native::StdVideoH265SequenceParameterSetVui {
    let video_full_range_flag = match params.color_range {
        ColorRange::Full => 1,
        ColorRange::Limited => 0,
    };
    let color_description: CodecColorDescription = params.color_space.into();

    vk::native::StdVideoH265SequenceParameterSetVui {
        flags: vk::native::StdVideoH265SpsVuiFlags {
            _bitfield_align_1: [],
            _bitfield_1: vk::native::StdVideoH265SpsVuiFlags::new_bitfield_1(
                0, // aspect_ratio_info_present_flag,
                0, // overscan_info_present_flag,
                0, // overscan_appropriate_flag,
                1, // video_signal_type_present_flag,
                video_full_range_flag,
                1, // colour_description_present_flag,
                0, // chroma_loc_info_present_flag,
                0, // neutral_chroma_indication_flag,
                0, // field_seq_flag,
                0, // frame_field_info_present_flag,
                0, // default_display_window_flag,
                1, // vui_timing_info_present_flag,
                1, // vui_poc_proportional_to_timing_flag,
                0, // vui_hrd_parameters_present_flag,
                0, // bitstream_restriction_flag,
                0, // tiles_fixed_structure_flag,
                0, // motion_vectors_over_pic_boundaries_flag,
                0, // restricted_ref_pic_lists_flag,
            ),
            __bindgen_padding_0: 0,
        },
        aspect_ratio_idc: 0,
        sar_width: 0,
        sar_height: 0,
        video_format: 5, // unspecified
        colour_primaries: color_description.colour_primaries,
        transfer_characteristics: color_description.transfer_characteristics,
        matrix_coeffs: color_description.matrix_coefficients,
        chroma_sample_loc_type_top_field: 0,
        chroma_sample_loc_type_bottom_field: 0,
        reserved1: 0,
        reserved2: 0,
        def_disp_win_left_offset: 0,
        def_disp_win_right_offset: 0,
        def_disp_win_top_offset: 0,
        def_disp_win_bottom_offset: 0,
        vui_num_units_in_tick: params.framerate.denominator.get(),
        vui_time_scale: params.framerate.numerator,
        vui_num_ticks_poc_diff_one_minus1: 0,
        min_spatial_segmentation_idc: 0,
        reserved3: 0,
        max_bytes_per_pic_denom: 0,
        max_bits_per_min_cu_denom: 0,
        log2_max_mv_length_horizontal: 0,
        log2_max_mv_length_vertical: 0,
        pHrdParameters: std::ptr::null(),
    }
}

impl VkH265VideoParameterSet {
    pub(crate) fn new_encode(params: &FullEncoderParameters<H265Codec>) -> Self {
        let profile_tier_level = Box::new(profile_tier_level(params));

        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr(params));

        Self {
            vps: vk::native::StdVideoH265VideoParameterSet {
                reserved1: 0,
                flags: vk::native::StdVideoH265VpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265VpsFlags::new_bitfield_1(1, 1, 1, 1),
                    __bindgen_padding_0: [0; 3],
                },
                vps_video_parameter_set_id: 0,
                vps_max_sub_layers_minus1: 0,
                reserved2: 0,
                vps_num_units_in_tick: params.framerate.denominator.get(),
                vps_time_scale: params.framerate.numerator,
                vps_num_ticks_poc_diff_one_minus1: 0,
                reserved3: 0,
                pHrdParameters: std::ptr::null(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pProfileTierLevel: profile_tier_level.as_ref(),
            },
            _profile_tier_level: profile_tier_level,
            _dec_pic_buf_mgr: dec_pic_buf_mgr,
        }
    }

    pub(crate) fn from_parsed(vps: &Vps) -> Self {
        let profile_tier_level = Box::new(profile_tier_level_from_parsed(&vps.profile_tier_level));
        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr_from_parsed(&vps.sub_layer_ordering_info));

        let mut flags: vk::native::StdVideoH265VpsFlags = unsafe { std::mem::zeroed() };
        flags.set_vps_temporal_id_nesting_flag(vps.vps_temporal_id_nesting_flag as u32);
        flags.set_vps_sub_layer_ordering_info_present_flag(
            vps.sub_layer_ordering_info
                .sub_layer_ordering_info_present_flag as u32,
        );
        flags.set_vps_timing_info_present_flag(vps.vps_timing_info_present_flag as u32);
        flags.set_vps_poc_proportional_to_timing_flag(
            vps.vps_poc_proportional_to_timing_flag as u32,
        );

        Self {
            vps: vk::native::StdVideoH265VideoParameterSet {
                flags,
                vps_video_parameter_set_id: vps.vps_video_parameter_set_id,
                vps_max_sub_layers_minus1: vps.vps_max_sub_layers_minus1,
                reserved1: 0,
                reserved2: 0,
                vps_num_units_in_tick: vps.vps_num_units_in_tick,
                vps_time_scale: vps.vps_time_scale,
                vps_num_ticks_poc_diff_one_minus1: vps.vps_num_ticks_poc_diff_one_minus1,
                reserved3: 0,
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pHrdParameters: std::ptr::null(),
                pProfileTierLevel: profile_tier_level.as_ref(),
            },
            _profile_tier_level: profile_tier_level,
            _dec_pic_buf_mgr: dec_pic_buf_mgr,
        }
    }
}

pub(crate) struct VkH265SequenceParameterSet {
    pub(crate) sps: vk::native::StdVideoH265SequenceParameterSet,
    _profile_tier_level: Option<Box<vk::native::StdVideoH265ProfileTierLevel>>,
    _dec_pic_buf_mgr: Option<Box<vk::native::StdVideoH265DecPicBufMgr>>,
    _scaling_lists: Option<Box<vk::native::StdVideoH265ScalingLists>>,
    _short_term_ref_pic_sets: Option<Box<[vk::native::StdVideoH265ShortTermRefPicSet]>>,
    _long_term_ref_pics_sps: Option<Box<vk::native::StdVideoH265LongTermRefPicsSps>>,
    _vui: Option<Box<vk::native::StdVideoH265SequenceParameterSetVui>>,
}

unsafe impl Send for VkH265SequenceParameterSet {}
unsafe impl Sync for VkH265SequenceParameterSet {}

impl VkH265SequenceParameterSet {
    pub(crate) fn new_encode(
        params: &FullEncoderParameters<H265Codec>,
        caps: &vk::VideoEncodeH265CapabilitiesKHR<'_>,
    ) -> Self {
        let profile_tier_level = Box::new(profile_tier_level(params));
        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr(params));
        let vui = Box::new(vui(params));

        let ctb_log2_size = largest_supported_ctb_log2_size(caps.ctb_sizes);

        let min_cb_log2_size: u32 = 3; // MinCbSizeY = 8
        let log2_diff_max_min_luma_coding_block_size = ctb_log2_size - min_cb_log2_size;

        let min_tb_log2_size: u32 = 2; // MinTbSizeY = 4
        // MaxTbLog2SizeY = min(5, ctb_log2_size) per H.265 spec: MaxTbSizeY can be at most 32
        let max_tb_log2_size = ctb_log2_size.min(5);
        let log2_diff_max_min_luma_transform_block_size = max_tb_log2_size - min_tb_log2_size;

        let sample_adaptive_offset_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SAMPLE_ADAPTIVE_OFFSET_ENABLED_FLAG_SET)
            as u32;
        let sps_temporal_mvp_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SPS_TEMPORAL_MVP_ENABLED_FLAG_SET)
            as u32;

        Self {
            sps: vk::native::StdVideoH265SequenceParameterSet {
                flags: vk::native::StdVideoH265SpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265SpsFlags::new_bitfield_1(
                        1, // sps_temporal_id_nesting_flag
                        0, // separate_colour_plane_flag
                        0, // conformance_window_flag (driver will override if needed)
                        0, // sps_sub_layer_ordering_info_present_flag
                        0, // scaling_list_enabled_flag
                        0, // sps_scaling_list_data_present_flag
                        1, // amp_enabled_flag
                        sample_adaptive_offset_enabled_flag,
                        0, // pcm_enabled_flag
                        0, // pcm_loop_filter_disabled_flag (irrelevant when pcm disabled)
                        0, // long_term_ref_pics_present_flag
                        sps_temporal_mvp_enabled_flag,
                        1, // strong_intra_smoothing_enabled_flag
                        1, // vui_parameters_present_flag
                        0, // sps_extension_present_flag
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0, // range extension
                        0,
                        0,
                        0,
                        0,
                        0, // scc extension
                    ),
                },
                chroma_format_idc:
                    vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
                pic_width_in_luma_samples: params.width.get(),
                pic_height_in_luma_samples: params.height.get(),
                sps_video_parameter_set_id: 0,
                sps_max_sub_layers_minus1: 0,
                sps_seq_parameter_set_id: 0,
                bit_depth_luma_minus8: 0,
                bit_depth_chroma_minus8: 0,
                log2_max_pic_order_cnt_lsb_minus4: 4,
                log2_min_luma_coding_block_size_minus3: (min_cb_log2_size - 3) as u8,
                log2_diff_max_min_luma_coding_block_size: log2_diff_max_min_luma_coding_block_size
                    as u8,
                log2_min_luma_transform_block_size_minus2: (min_tb_log2_size - 2) as u8,
                log2_diff_max_min_luma_transform_block_size:
                    log2_diff_max_min_luma_transform_block_size as u8,
                // max depth = CtbLog2SizeY - MinTbLog2SizeY = ctb_log2_size - min_tb_log2_size
                max_transform_hierarchy_depth_inter: (ctb_log2_size - min_tb_log2_size) as u8,
                max_transform_hierarchy_depth_intra: (ctb_log2_size - min_tb_log2_size) as u8,
                num_short_term_ref_pic_sets: 0, // ref sets are in each slice header
                num_long_term_ref_pics_sps: 0,
                pcm_sample_bit_depth_luma_minus1: 0,   // disabled
                pcm_sample_bit_depth_chroma_minus1: 0, // disabled
                log2_min_pcm_luma_coding_block_size_minus3: 0, // disabled
                log2_diff_max_min_pcm_luma_coding_block_size: 0, //disabled
                reserved1: 0,
                reserved2: 0,
                palette_max_size: 0,                              //disabled
                delta_palette_max_predictor_size: 0,              //disabled
                motion_vector_resolution_control_idc: 0,          //disabled
                sps_num_palette_predictor_initializers_minus1: 0, //disabled
                conf_win_left_offset: 0,
                conf_win_right_offset: 0,
                conf_win_top_offset: 0,
                conf_win_bottom_offset: 0,
                pProfileTierLevel: profile_tier_level.as_ref(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pScalingLists: std::ptr::null(),
                pShortTermRefPicSet: std::ptr::null(),
                pLongTermRefPicsSps: std::ptr::null(),
                pSequenceParameterSetVui: vui.as_ref(),
                pPredictorPaletteEntries: std::ptr::null(),
            },

            _profile_tier_level: Some(profile_tier_level),
            _dec_pic_buf_mgr: Some(dec_pic_buf_mgr),
            _scaling_lists: None,
            _short_term_ref_pic_sets: None,
            _long_term_ref_pics_sps: None,
            _vui: Some(vui),
        }
    }

    pub(crate) fn from_parsed(sps: &Sps) -> Self {
        let profile_tier_level = Box::new(profile_tier_level_from_parsed(&sps.profile_tier_level));
        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr_from_parsed(&sps.sub_layer_ordering_info));

        let scaling_lists = sps
            .effective_scaling_lists()
            .map(|lists| Box::new(scaling_lists_from_parsed(&lists)));
        let p_scaling_lists = scaling_lists
            .as_deref()
            .map_or(std::ptr::null(), |l| l as *const _);

        let short_term_ref_pic_sets = if sps.short_term_ref_pic_sets.is_empty() {
            None
        } else {
            Some(
                sps.short_term_ref_pic_sets
                    .iter()
                    .map(short_term_ref_pic_set_from_parsed)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        };
        let p_short_term_ref_pic_set = short_term_ref_pic_sets
            .as_deref()
            .map_or(std::ptr::null(), <[_]>::as_ptr);

        let long_term_ref_pics_sps =
            if sps.long_term_ref_pics_present_flag && !sps.long_term_ref_pics.is_empty() {
                Some(Box::new(long_term_ref_pics_sps_from_parsed(
                    &sps.long_term_ref_pics,
                )))
            } else {
                None
            };
        let p_long_term_ref_pics_sps = long_term_ref_pics_sps
            .as_deref()
            .map_or(std::ptr::null(), |l| l as *const _);

        let vui = sps.vui.as_ref().map(|v| Box::new(vui_from_parsed(v)));
        let p_vui = vui.as_deref().map_or(std::ptr::null(), |v| v as *const _);

        let mut flags: vk::native::StdVideoH265SpsFlags = unsafe { std::mem::zeroed() };
        flags.set_sps_temporal_id_nesting_flag(sps.sps_temporal_id_nesting_flag as u32);
        flags.set_separate_colour_plane_flag(sps.separate_colour_plane_flag as u32);
        flags.set_conformance_window_flag(sps.conformance_window.is_some() as u32);
        flags.set_sps_sub_layer_ordering_info_present_flag(
            sps.sub_layer_ordering_info
                .sub_layer_ordering_info_present_flag as u32,
        );
        flags.set_scaling_list_enabled_flag(sps.scaling_list_enabled_flag as u32);
        flags.set_sps_scaling_list_data_present_flag(sps.sps_scaling_list_data_present_flag as u32);
        flags.set_amp_enabled_flag(sps.amp_enabled_flag as u32);
        flags.set_sample_adaptive_offset_enabled_flag(
            sps.sample_adaptive_offset_enabled_flag as u32,
        );
        flags.set_pcm_enabled_flag(sps.pcm.is_some() as u32);
        flags.set_pcm_loop_filter_disabled_flag(
            sps.pcm.is_some_and(|p| p.pcm_loop_filter_disabled_flag) as u32,
        );
        flags.set_long_term_ref_pics_present_flag(sps.long_term_ref_pics_present_flag as u32);
        flags.set_sps_temporal_mvp_enabled_flag(sps.sps_temporal_mvp_enabled_flag as u32);
        flags.set_strong_intra_smoothing_enabled_flag(
            sps.strong_intra_smoothing_enabled_flag as u32,
        );
        flags.set_vui_parameters_present_flag(sps.vui.is_some() as u32);
        flags.set_sps_extension_present_flag(sps.sps_extension_present_flag as u32);
        flags.set_sps_range_extension_flag(sps.sps_range_extension.is_some() as u32);
        if let Some(ext) = sps.sps_range_extension {
            flags.set_transform_skip_rotation_enabled_flag(
                ext.transform_skip_rotation_enabled_flag as u32,
            );
            flags.set_transform_skip_context_enabled_flag(
                ext.transform_skip_context_enabled_flag as u32,
            );
            flags.set_implicit_rdpcm_enabled_flag(ext.implicit_rdpcm_enabled_flag as u32);
            flags.set_explicit_rdpcm_enabled_flag(ext.explicit_rdpcm_enabled_flag as u32);
            flags.set_extended_precision_processing_flag(
                ext.extended_precision_processing_flag as u32,
            );
            flags.set_intra_smoothing_disabled_flag(ext.intra_smoothing_disabled_flag as u32);
            flags.set_high_precision_offsets_enabled_flag(
                ext.high_precision_offsets_enabled_flag as u32,
            );
            flags.set_persistent_rice_adaptation_enabled_flag(
                ext.persistent_rice_adaptation_enabled_flag as u32,
            );
            flags.set_cabac_bypass_alignment_enabled_flag(
                ext.cabac_bypass_alignment_enabled_flag as u32,
            );
        }
        flags.set_sps_scc_extension_flag(sps.sps_scc_extension_flag as u32);

        let pcm = sps.pcm.unwrap_or_default();
        let conf_win = sps.conformance_window.unwrap_or_default();

        Self {
            sps: vk::native::StdVideoH265SequenceParameterSet {
                flags,
                chroma_format_idc: u32::from(sps.chroma_format_idc),
                pic_width_in_luma_samples: sps.pic_width_in_luma_samples,
                pic_height_in_luma_samples: sps.pic_height_in_luma_samples,
                sps_video_parameter_set_id: sps.sps_video_parameter_set_id,
                sps_max_sub_layers_minus1: sps.sps_max_sub_layers_minus1,
                sps_seq_parameter_set_id: sps.sps_seq_parameter_set_id,
                bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
                bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
                log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
                log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
                log2_diff_max_min_luma_coding_block_size: sps
                    .log2_diff_max_min_luma_coding_block_size,
                log2_min_luma_transform_block_size_minus2: sps
                    .log2_min_luma_transform_block_size_minus2,
                log2_diff_max_min_luma_transform_block_size: sps
                    .log2_diff_max_min_luma_transform_block_size,
                max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
                max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
                num_short_term_ref_pic_sets: sps.short_term_ref_pic_sets.len() as u8,
                num_long_term_ref_pics_sps: sps.long_term_ref_pics.len() as u8,
                pcm_sample_bit_depth_luma_minus1: pcm.pcm_sample_bit_depth_luma_minus1,
                pcm_sample_bit_depth_chroma_minus1: pcm.pcm_sample_bit_depth_chroma_minus1,
                log2_min_pcm_luma_coding_block_size_minus3: pcm
                    .log2_min_pcm_luma_coding_block_size_minus3,
                log2_diff_max_min_pcm_luma_coding_block_size: pcm
                    .log2_diff_max_min_pcm_luma_coding_block_size,
                reserved1: 0,
                reserved2: 0,
                palette_max_size: 0,
                delta_palette_max_predictor_size: 0,
                motion_vector_resolution_control_idc: 0,
                sps_num_palette_predictor_initializers_minus1: 0,
                conf_win_left_offset: conf_win.left_offset,
                conf_win_right_offset: conf_win.right_offset,
                conf_win_top_offset: conf_win.top_offset,
                conf_win_bottom_offset: conf_win.bottom_offset,
                pProfileTierLevel: profile_tier_level.as_ref(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pScalingLists: p_scaling_lists,
                pShortTermRefPicSet: p_short_term_ref_pic_set,
                pLongTermRefPicsSps: p_long_term_ref_pics_sps,
                pSequenceParameterSetVui: p_vui,
                pPredictorPaletteEntries: std::ptr::null(),
            },
            _profile_tier_level: Some(profile_tier_level),
            _dec_pic_buf_mgr: Some(dec_pic_buf_mgr),
            _scaling_lists: scaling_lists,
            _short_term_ref_pic_sets: short_term_ref_pic_sets,
            _long_term_ref_pics_sps: long_term_ref_pics_sps,
            _vui: vui,
        }
    }
}

fn largest_supported_ctb_log2_size(ctb_sizes: vk::VideoEncodeH265CtbSizeFlagsKHR) -> u32 {
    if ctb_sizes.contains(vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_64) {
        6
    } else if ctb_sizes.contains(vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_32) {
        5
    } else {
        4
    }
}

pub(crate) struct VkH265PictureParameterSet {
    pub(crate) pps: vk::native::StdVideoH265PictureParameterSet,
    _scaling_lists: Option<Box<vk::native::StdVideoH265ScalingLists>>,
}

unsafe impl Send for VkH265PictureParameterSet {}
unsafe impl Sync for VkH265PictureParameterSet {}

impl VkH265PictureParameterSet {
    pub(crate) fn new_encode(caps: &vk::VideoEncodeH265CapabilitiesKHR<'_>) -> Self {
        let sign_data_hiding_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SIGN_DATA_HIDING_ENABLED_FLAG_SET)
            as u32;
        let transform_skip_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::TRANSFORM_SKIP_ENABLED_FLAG_SET)
            as u32;

        Self {
            pps: vk::native::StdVideoH265PictureParameterSet {
                flags: vk::native::StdVideoH265PpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265PpsFlags::new_bitfield_1(
                        0, // dependent_slice_segments_enabled_flag
                        0, // output_flag_present_flag
                        sign_data_hiding_enabled_flag,
                        0, // cabac_init_present_flag
                        0, // constrained_intra_pred_flag
                        transform_skip_enabled_flag,
                        1, // cu_qp_delta_enabled_flag
                        0, // pps_slice_chroma_qp_offsets_present_flag
                        0, // weighted_pred_flag
                        0, // weighted_bipred_flag
                        0, // transquant_bypass_enabled_flag
                        0, // tiles_enabled_flag
                        0, // entropy_coding_sync_enabled_flag
                        0, // uniform_spacing_flag
                        0, // loop_filter_across_tiles_enabled_flag
                        1, // pps_loop_filter_across_slices_enabled_flag
                        0, // deblocking_filter_control_present_flag
                        0, // deblocking_filter_override_enabled_flag
                        0, // pps_deblocking_filter_disabled_flag
                        0, // pps_scaling_list_data_present_flag
                        0, // lists_modification_present_flag
                        0, // slice_segment_header_extension_present_flag
                        0, // pps_extension_present_flag
                        0, // cross_component_prediction_enabled_flag
                        0, // chroma_qp_offset_list_enabled_flag
                        0, // pps_curr_pic_ref_enabled_flag
                        0, // residual_adaptive_colour_transform_enabled_flag
                        0, // pps_slice_act_qp_offsets_present_flag
                        0, // pps_palette_predictor_initializers_present_flag
                        0, // monochrome_palette_flag
                        0, // pps_range_extension_flag
                    ),
                },
                sps_video_parameter_set_id: 0,
                pps_seq_parameter_set_id: 0,
                pps_pic_parameter_set_id: 0,
                reserved1: 0,
                reserved2: 0,
                num_extra_slice_header_bits: 0,
                num_ref_idx_l0_default_active_minus1: 0,
                num_ref_idx_l1_default_active_minus1: 0,
                init_qp_minus26: 0,
                diff_cu_qp_delta_depth: 1,
                pps_cb_qp_offset: 0,
                pps_cr_qp_offset: 0,
                pps_beta_offset_div2: 0,
                pps_tc_offset_div2: 0,
                log2_parallel_merge_level_minus2: 0,
                log2_max_transform_skip_block_size_minus2: 0,
                diff_cu_chroma_qp_offset_depth: 0,
                chroma_qp_offset_list_len_minus1: 0,
                cb_qp_offset_list: [0; 6],
                cr_qp_offset_list: [0; 6],
                log2_sao_offset_scale_luma: 0,
                log2_sao_offset_scale_chroma: 0,
                pps_act_y_qp_offset_plus5: 0,
                pps_act_cb_qp_offset_plus5: 0,
                pps_act_cr_qp_offset_plus3: 0,
                pps_num_palette_predictor_initializers: 0,
                luma_bit_depth_entry_minus8: 0,
                chroma_bit_depth_entry_minus8: 0,
                num_tile_columns_minus1: 0,
                num_tile_rows_minus1: 0,
                column_width_minus1: [0; 19],
                row_height_minus1: [0; 21],
                reserved3: 0,
                pScalingLists: std::ptr::null(),
                pPredictorPaletteEntries: std::ptr::null(),
            },
            _scaling_lists: None,
        }
    }

    pub(crate) fn from_parsed(pps: &Pps, sps_video_parameter_set_id: u8) -> Self {
        let scaling_lists = pps
            .scaling_lists
            .as_ref()
            .map(|lists| Box::new(scaling_lists_from_parsed(lists)));
        let p_scaling_lists = scaling_lists
            .as_deref()
            .map_or(std::ptr::null(), |l| l as *const _);

        let mut flags: vk::native::StdVideoH265PpsFlags = unsafe { std::mem::zeroed() };
        flags.set_dependent_slice_segments_enabled_flag(
            pps.dependent_slice_segments_enabled_flag as u32,
        );
        flags.set_output_flag_present_flag(pps.output_flag_present_flag as u32);
        flags.set_sign_data_hiding_enabled_flag(pps.sign_data_hiding_enabled_flag as u32);
        flags.set_cabac_init_present_flag(pps.cabac_init_present_flag as u32);
        flags.set_constrained_intra_pred_flag(pps.constrained_intra_pred_flag as u32);
        flags.set_transform_skip_enabled_flag(pps.transform_skip_enabled_flag as u32);
        flags.set_cu_qp_delta_enabled_flag(pps.cu_qp_delta_enabled_flag as u32);
        flags.set_pps_slice_chroma_qp_offsets_present_flag(
            pps.pps_slice_chroma_qp_offsets_present_flag as u32,
        );
        flags.set_weighted_pred_flag(pps.weighted_pred_flag as u32);
        flags.set_weighted_bipred_flag(pps.weighted_bipred_flag as u32);
        flags.set_transquant_bypass_enabled_flag(pps.transquant_bypass_enabled_flag as u32);
        flags.set_tiles_enabled_flag(pps.tiles_enabled_flag as u32);
        flags.set_entropy_coding_sync_enabled_flag(pps.entropy_coding_sync_enabled_flag as u32);
        flags.set_uniform_spacing_flag(pps.tiles.uniform_spacing_flag as u32);
        flags.set_loop_filter_across_tiles_enabled_flag(
            pps.tiles.loop_filter_across_tiles_enabled_flag as u32,
        );
        flags.set_pps_loop_filter_across_slices_enabled_flag(
            pps.pps_loop_filter_across_slices_enabled_flag as u32,
        );
        flags.set_deblocking_filter_control_present_flag(
            pps.deblocking_filter_control_present_flag as u32,
        );
        flags.set_deblocking_filter_override_enabled_flag(
            pps.deblocking_filter_override_enabled_flag as u32,
        );
        flags.set_pps_deblocking_filter_disabled_flag(
            pps.pps_deblocking_filter_disabled_flag as u32,
        );
        flags.set_pps_scaling_list_data_present_flag(pps.pps_scaling_list_data_present_flag as u32);
        flags.set_lists_modification_present_flag(pps.lists_modification_present_flag as u32);
        flags.set_slice_segment_header_extension_present_flag(
            pps.slice_segment_header_extension_present_flag as u32,
        );
        flags.set_pps_extension_present_flag(pps.pps_extension_present_flag as u32);
        flags.set_pps_range_extension_flag(pps.pps_range_extension.is_some() as u32);
        if let Some(ext) = &pps.pps_range_extension {
            flags.set_cross_component_prediction_enabled_flag(
                ext.cross_component_prediction_enabled_flag as u32,
            );
            flags.set_chroma_qp_offset_list_enabled_flag(
                ext.chroma_qp_offset_list_enabled_flag as u32,
            );
        }

        let mut column_width_minus1 = [0u16; 19];
        for (dst, &src) in column_width_minus1
            .iter_mut()
            .zip(pps.tiles.column_width_minus1.iter())
        {
            *dst = src;
        }
        let mut row_height_minus1 = [0u16; 21];
        for (dst, &src) in row_height_minus1
            .iter_mut()
            .zip(pps.tiles.row_height_minus1.iter())
        {
            *dst = src;
        }

        let range_ext = pps.pps_range_extension.clone().unwrap_or_default();

        Self {
            pps: vk::native::StdVideoH265PictureParameterSet {
                flags,
                pps_pic_parameter_set_id: pps.pps_pic_parameter_set_id,
                pps_seq_parameter_set_id: pps.pps_seq_parameter_set_id,
                sps_video_parameter_set_id,
                num_extra_slice_header_bits: pps.num_extra_slice_header_bits,
                num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_l0_default_active_minus1,
                num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_l1_default_active_minus1,
                init_qp_minus26: pps.init_qp_minus26,
                diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth,
                pps_cb_qp_offset: pps.pps_cb_qp_offset,
                pps_cr_qp_offset: pps.pps_cr_qp_offset,
                pps_beta_offset_div2: pps.pps_beta_offset_div2,
                pps_tc_offset_div2: pps.pps_tc_offset_div2,
                log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
                log2_max_transform_skip_block_size_minus2: range_ext
                    .log2_max_transform_skip_block_size_minus2,
                diff_cu_chroma_qp_offset_depth: range_ext.diff_cu_chroma_qp_offset_depth,
                chroma_qp_offset_list_len_minus1: range_ext.chroma_qp_offset_list_len_minus1,
                cb_qp_offset_list: range_ext.cb_qp_offset_list,
                cr_qp_offset_list: range_ext.cr_qp_offset_list,
                log2_sao_offset_scale_luma: range_ext.log2_sao_offset_scale_luma,
                log2_sao_offset_scale_chroma: range_ext.log2_sao_offset_scale_chroma,
                pps_act_y_qp_offset_plus5: 0,
                pps_act_cb_qp_offset_plus5: 0,
                pps_act_cr_qp_offset_plus3: 0,
                pps_num_palette_predictor_initializers: 0,
                luma_bit_depth_entry_minus8: 0,
                chroma_bit_depth_entry_minus8: 0,
                num_tile_columns_minus1: pps.tiles.num_tile_columns_minus1,
                num_tile_rows_minus1: pps.tiles.num_tile_rows_minus1,
                reserved1: 0,
                reserved2: 0,
                column_width_minus1,
                row_height_minus1,
                reserved3: 0,
                pScalingLists: p_scaling_lists,
                pPredictorPaletteEntries: std::ptr::null(),
            },
            _scaling_lists: scaling_lists,
        }
    }
}

fn profile_tier_level_from_parsed(
    ptl: &ProfileTierLevel,
) -> vk::native::StdVideoH265ProfileTierLevel {
    let mut flags: vk::native::StdVideoH265ProfileTierLevelFlags = unsafe { std::mem::zeroed() };
    flags.set_general_tier_flag(ptl.general_tier_flag as u32);
    flags.set_general_progressive_source_flag(ptl.general_progressive_source_flag as u32);
    flags.set_general_interlaced_source_flag(ptl.general_interlaced_source_flag as u32);
    flags.set_general_non_packed_constraint_flag(ptl.general_non_packed_constraint_flag as u32);
    flags.set_general_frame_only_constraint_flag(ptl.general_frame_only_constraint_flag as u32);

    vk::native::StdVideoH265ProfileTierLevel {
        flags,
        general_profile_idc: h265_profile_idc_to_vk(
            ptl.general_profile_idc,
            ptl.general_profile_compatibility_flags,
        ),
        general_level_idc: h265_level_idc_to_vk(ptl.general_level_idc),
    }
}

fn dec_pic_buf_mgr_from_parsed(
    info: &SubLayerOrderingInfo,
) -> vk::native::StdVideoH265DecPicBufMgr {
    vk::native::StdVideoH265DecPicBufMgr {
        max_latency_increase_plus1: info.max_latency_increase_plus1,
        max_dec_pic_buffering_minus1: info.max_dec_pic_buffering_minus1,
        max_num_reorder_pics: info.max_num_reorder_pics,
    }
}

fn scaling_lists_from_parsed(lists: &ScalingLists) -> vk::native::StdVideoH265ScalingLists {
    vk::native::StdVideoH265ScalingLists {
        ScalingList4x4: lists.scaling_list_4x4,
        ScalingList8x8: lists.scaling_list_8x8,
        ScalingList16x16: lists.scaling_list_16x16,
        ScalingList32x32: lists.scaling_list_32x32,
        ScalingListDCCoef16x16: lists.scaling_list_dc_coef_16x16,
        ScalingListDCCoef32x32: lists.scaling_list_dc_coef_32x32,
    }
}

fn short_term_ref_pic_set_from_parsed(
    rps: &ShortTermRefPicSet,
) -> vk::native::StdVideoH265ShortTermRefPicSet {
    let mut flags: vk::native::StdVideoH265ShortTermRefPicSetFlags = unsafe { std::mem::zeroed() };
    flags.set_inter_ref_pic_set_prediction_flag(rps.inter_ref_pic_set_prediction_flag as u32);
    flags.set_delta_rps_sign(rps.delta_rps_sign as u32);

    vk::native::StdVideoH265ShortTermRefPicSet {
        flags,
        delta_idx_minus1: u32::from(rps.delta_idx_minus1),
        use_delta_flag: rps.use_delta_flag_mask,
        abs_delta_rps_minus1: rps.abs_delta_rps_minus1,
        used_by_curr_pic_flag: rps.used_by_curr_pic_flag_mask,
        used_by_curr_pic_s0_flag: rps.used_by_curr_pic_s0_mask(),
        used_by_curr_pic_s1_flag: rps.used_by_curr_pic_s1_mask(),
        reserved1: 0,
        reserved2: 0,
        reserved3: 0,
        num_negative_pics: rps.num_negative_pics,
        num_positive_pics: rps.num_positive_pics,
        delta_poc_s0_minus1: rps.delta_poc_s0_minus1,
        delta_poc_s1_minus1: rps.delta_poc_s1_minus1,
    }
}

fn long_term_ref_pics_sps_from_parsed(
    entries: &[LongTermRefPicSps],
) -> vk::native::StdVideoH265LongTermRefPicsSps {
    let mut used_by_curr_pic_lt_sps_flag = 0u32;
    let mut lt_ref_pic_poc_lsb_sps = [0u32; 32];

    for (i, entry) in entries.iter().take(32).enumerate() {
        lt_ref_pic_poc_lsb_sps[i] = u32::from(entry.poc_lsb);
        if entry.used_by_curr_pic {
            used_by_curr_pic_lt_sps_flag |= 1u32 << i;
        }
    }

    vk::native::StdVideoH265LongTermRefPicsSps {
        used_by_curr_pic_lt_sps_flag,
        lt_ref_pic_poc_lsb_sps,
    }
}

fn vui_from_parsed(vui: &VuiParameters) -> vk::native::StdVideoH265SequenceParameterSetVui {
    let mut flags: vk::native::StdVideoH265SpsVuiFlags = unsafe { std::mem::zeroed() };
    flags.set_aspect_ratio_info_present_flag(vui.aspect_ratio_info_present_flag as u32);
    flags.set_overscan_info_present_flag(vui.overscan_info_present_flag as u32);
    flags.set_overscan_appropriate_flag(vui.overscan_appropriate_flag as u32);
    flags.set_video_signal_type_present_flag(vui.video_signal_type_present_flag as u32);
    flags.set_video_full_range_flag(vui.video_full_range_flag as u32);
    flags.set_colour_description_present_flag(vui.colour_description_present_flag as u32);
    flags.set_chroma_loc_info_present_flag(vui.chroma_loc_info_present_flag as u32);
    flags.set_neutral_chroma_indication_flag(vui.neutral_chroma_indication_flag as u32);
    flags.set_field_seq_flag(vui.field_seq_flag as u32);
    flags.set_frame_field_info_present_flag(vui.frame_field_info_present_flag as u32);
    flags.set_default_display_window_flag(vui.default_display_window_flag as u32);
    flags.set_vui_timing_info_present_flag(vui.vui_timing_info_present_flag as u32);
    flags.set_vui_poc_proportional_to_timing_flag(vui.vui_poc_proportional_to_timing_flag as u32);
    // HRD parameters are skipped by the parser so `pHrdParameters` is null; keep the presence flag
    // 0 so drivers do not dereference a null `pHrdParameters` pointer.
    flags.set_vui_hrd_parameters_present_flag(0);
    flags.set_bitstream_restriction_flag(vui.bitstream_restriction_flag as u32);
    flags.set_tiles_fixed_structure_flag(vui.tiles_fixed_structure_flag as u32);
    flags.set_motion_vectors_over_pic_boundaries_flag(
        vui.motion_vectors_over_pic_boundaries_flag as u32,
    );
    flags.set_restricted_ref_pic_lists_flag(vui.restricted_ref_pic_lists_flag as u32);

    vk::native::StdVideoH265SequenceParameterSetVui {
        flags,
        aspect_ratio_idc: u32::from(vui.aspect_ratio_idc),
        sar_width: vui.sar_width,
        sar_height: vui.sar_height,
        video_format: vui.video_format,
        colour_primaries: vui.colour_primaries,
        transfer_characteristics: vui.transfer_characteristics,
        matrix_coeffs: vui.matrix_coeffs,
        chroma_sample_loc_type_top_field: vui.chroma_sample_loc_type_top_field,
        chroma_sample_loc_type_bottom_field: vui.chroma_sample_loc_type_bottom_field,
        reserved1: 0,
        reserved2: 0,
        def_disp_win_left_offset: vui.def_disp_win_left_offset,
        def_disp_win_right_offset: vui.def_disp_win_right_offset,
        def_disp_win_top_offset: vui.def_disp_win_top_offset,
        def_disp_win_bottom_offset: vui.def_disp_win_bottom_offset,
        vui_num_units_in_tick: vui.vui_num_units_in_tick,
        vui_time_scale: vui.vui_time_scale,
        vui_num_ticks_poc_diff_one_minus1: vui.vui_num_ticks_poc_diff_one_minus1,
        min_spatial_segmentation_idc: vui.min_spatial_segmentation_idc,
        reserved3: 0,
        max_bytes_per_pic_denom: vui.max_bytes_per_pic_denom,
        max_bits_per_min_cu_denom: vui.max_bits_per_min_cu_denom,
        log2_max_mv_length_horizontal: vui.log2_max_mv_length_horizontal,
        log2_max_mv_length_vertical: vui.log2_max_mv_length_vertical,
        pHrdParameters: std::ptr::null(),
    }
}

pub(crate) fn h265_profile_idc_to_vk(
    profile_idc: u8,
    compatibility_flags: u32,
) -> vk::native::StdVideoH265ProfileIdc {
    match profile_idc {
        1 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
        2 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
        3 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_STILL_PICTURE,
        4 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_FORMAT_RANGE_EXTENSIONS,
        9 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_SCC_EXTENSIONS,
        // ITU-T H.265 §A.3.2: general_profile_compatibility_flag[1] (bit 30) indicates Main conformance.
        0 if (compatibility_flags & (1 << 30)) != 0 => {
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
        }
        // ITU-T H.265 §A.3.3: general_profile_compatibility_flag[2] (bit 29) indicates Main 10 conformance.
        0 if (compatibility_flags & (1 << 29)) != 0 => {
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
        }
        _ => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_INVALID,
    }
}

pub(crate) fn h265_level_idc_to_vk(level_idc: u8) -> vk::native::StdVideoH265LevelIdc {
    match level_idc {
        30 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0,
        60 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0,
        63 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1,
        90 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0,
        93 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1,
        120 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0,
        123 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1,
        150 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0,
        153 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        156 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2,
        180 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0,
        183 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
        186 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
        _ => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_INVALID,
    }
}

pub(crate) fn h265_decode_profile_idc(
    sps: &Sps,
) -> Result<
    (
        vk::native::StdVideoH265ProfileIdc,
        vk::VideoComponentBitDepthFlagsKHR,
    ),
    VulkanDecoderError,
> {
    if sps.chroma_format_idc != 1 || sps.separate_colour_plane_flag {
        return Err(VulkanDecoderError::UnsupportedProfile(format!(
            "H.265 chroma_format_idc={} (separate_colour_plane_flag={}) is unsupported; only 4:2:0 is supported",
            sps.chroma_format_idc, sps.separate_colour_plane_flag
        )));
    }

    let ptl = &sps.profile_tier_level;
    match (sps.bit_depth_luma(), sps.bit_depth_chroma()) {
        (8, 8) => {
            // ITU-T H.265 §A.3.2: Main (1), Main Still Picture (3, strict subset of Main),
            // or general_profile_compatibility_flag[1] == 1 (bit 30).
            let is_main_compatible = matches!(ptl.general_profile_idc, 1 | 3)
                || (ptl.general_profile_compatibility_flags & (1 << 30)) != 0;
            if !is_main_compatible {
                return Err(VulkanDecoderError::UnsupportedProfile(format!(
                    "H.265 general_profile_idc={} is unsupported; 8-bit 4:2:0 requires a Main-compatible profile",
                    ptl.general_profile_idc
                )));
            }
            Ok((
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
                vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ))
        }
        (10, 10) => {
            // ITU-T H.265 §A.3.3: Main 10 (2) or general_profile_compatibility_flag[2] == 1 (bit 29).
            let is_main10_compatible = ptl.general_profile_idc == 2
                || (ptl.general_profile_compatibility_flags & (1 << 29)) != 0;
            if !is_main10_compatible {
                return Err(VulkanDecoderError::UnsupportedProfile(format!(
                    "H.265 general_profile_idc={} is unsupported; 10-bit 4:2:0 requires a Main10-compatible profile",
                    ptl.general_profile_idc
                )));
            }
            Ok((
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
                vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
            ))
        }
        (luma, chroma) => Err(VulkanDecoderError::UnsupportedProfile(format!(
            "H.265 bit depth luma={luma}/chroma={chroma} is unsupported; only 8-bit Main and 10-bit Main10 profiles are supported"
        ))),
    }
}

pub(crate) fn h265_decode_profile_info<'a>(
    sps: &Sps,
    decode_usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
) -> Result<(ProfileInfo<'a>, vk::native::StdVideoH265ProfileIdc), VulkanDecoderError> {
    let (profile_idc, bit_depth) = h265_decode_profile_idc(sps)?;
    let h265_profile_info: Box<dyn vk::ExtendsVideoProfileInfoKHR + Send + Sync> =
        Box::new(vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(profile_idc));
    let decode_usage_info: Box<dyn vk::ExtendsVideoProfileInfoKHR + Send + Sync> =
        Box::new(decode_usage_info);

    let profile_info = vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H265)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(bit_depth)
        .chroma_bit_depth(bit_depth);

    Ok((
        ProfileInfo::new(profile_info, vec![h265_profile_info, decode_usage_info]),
        profile_idc,
    ))
}

pub(crate) fn vk_to_h265_level_idc(
    level_idc: vk::native::StdVideoH265LevelIdc,
) -> Result<u8, VulkanDecoderError> {
    match level_idc {
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0 => Ok(30),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0 => Ok(60),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1 => Ok(63),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0 => Ok(90),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1 => Ok(93),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0 => Ok(120),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1 => Ok(123),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0 => Ok(150),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1 => Ok(153),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2 => Ok(156),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0 => Ok(180),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1 => Ok(183),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2 => Ok(186),
        _ => Err(VulkanDecoderError::InvalidInputData(format!(
            "unknown StdVideoH265LevelIdc: {level_idc}"
        ))),
    }
}
