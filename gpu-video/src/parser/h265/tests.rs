use std::sync::Arc;

use super::{
    BitstreamError, ParserErrorH265, ParserH265, ParserOptionsH265,
    au_splitter::{AccessUnitH265, ParsedNaluH265},
    bitstream::{BitReader, extract_rbsp},
    common::{
        DEFAULT_SCALING_LIST_4X4, DEFAULT_SCALING_LIST_8X8_INTER, DEFAULT_SCALING_LIST_8X8_INTRA,
        ScalingLists, ShortTermRefPicSet,
    },
    nalu::{NalUnitHeader, NalUnitType},
    poc_rps::{LongTermPoc, PictureKind, PocRpsTracker},
    pps::Pps,
    slice::{SliceSegmentHeader, SliceType},
    sps::{LongTermRefPicSps, Sps},
    vps::Vps,
};

const MAIN8_OPENGOP: &[u8] = include_bytes!("test_data/main8_bframes_opengop.hevc");
const MAIN10: &[u8] = include_bytes!("test_data/main10.hevc");
const MAIN8_NVENC: &[u8] = include_bytes!("test_data/main8_nvenc.hevc");

/// Small MSB-first bit writer for constructing synthetic HEVC RBSP/NAL payloads in tests.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn write_bit(&mut self, bit: bool) {
        if self.bit_len % 8 == 0 {
            self.bytes.push(0);
        }
        if bit {
            let byte_idx = self.bit_len / 8;
            let shift = 7 - (self.bit_len % 8);
            self.bytes[byte_idx] |= 1 << shift;
        }
        self.bit_len += 1;
    }

    fn write_bits(&mut self, value: u64, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((value >> shift) & 1) != 0);
        }
    }

    fn write_ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let bits = (u64::BITS - code.leading_zeros()) as u8;
        let leading_zeros = bits - 1;
        self.write_bits(0, leading_zeros);
        self.write_bits(code, bits);
    }

    fn write_se(&mut self, value: i32) {
        let code_num = if value <= 0 {
            (-2 * i64::from(value)) as u32
        } else {
            (2 * i64::from(value) - 1) as u32
        };
        self.write_ue(code_num);
    }

    fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        while self.bit_len % 8 != 0 {
            self.write_bit(false);
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Inserts `0x03` emulation-prevention bytes into an RBSP payload to form NAL body bytes.
fn insert_emulation_prevention(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 4);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros == 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn make_nal_header(nal_type: NalUnitType, layer_id: u8, temporal_id: u8) -> [u8; 2] {
    let b0 = ((nal_type.raw() & 0x3F) << 1) | ((layer_id >> 5) & 0x01);
    let b1 = ((layer_id & 0x1F) << 3) | ((temporal_id + 1) & 0x07);
    [b0, b1]
}

fn parse_all_aus(stream: &[u8], chunk_size: usize) -> Vec<AccessUnitH265> {
    let mut parser = ParserH265::new(ParserOptionsH265::default());
    let mut aus = Vec::new();
    for chunk in stream.chunks(chunk_size) {
        aus.extend(parser.parse(chunk, None).unwrap());
    }
    aus.extend(parser.flush().unwrap());
    aus
}

fn parse_stream_with_params(stream: &[u8]) -> (ParserH265, Vec<AccessUnitH265>) {
    let mut parser = ParserH265::default();
    let mut aus = parser.parse(stream, None).unwrap();
    aus.extend(parser.flush().unwrap());
    (parser, aus)
}

struct ExpectedSlice {
    nal_type: u8,
    slice_type: SliceType,
    poc_lsb: u16,
    st_rps_sps_flag: bool,
    st_rps_bits: u16,
    temporal_mvp: bool,
    poc_val: i32,
    st_curr_before: &'static [i32],
    st_curr_after: &'static [i32],
    st_foll: &'static [i32],
}

fn assert_slices_match(aus: &[AccessUnitH265], expected: &[ExpectedSlice]) {
    let mut tracker = PocRpsTracker::new();
    for (idx, exp) in expected.iter().enumerate() {
        let au = &aus[idx];
        let slice = au.first_slice().expect("AU must contain a slice");
        let indep = slice
            .header
            .independent
            .as_ref()
            .expect("first slice must be independent");

        assert!(slice.header.first_slice_segment_in_pic_flag, "slice {idx}");
        assert!(!slice.header.dependent_slice_segment_flag, "slice {idx}");
        assert_eq!(
            slice.nal_header.nal_unit_type.raw(),
            exp.nal_type,
            "slice {idx}"
        );
        assert_eq!(indep.slice_type, exp.slice_type, "slice {idx}");
        assert_eq!(indep.slice_pic_order_cnt_lsb, exp.poc_lsb, "slice {idx}");
        assert_eq!(
            indep.short_term_ref_pic_set_sps_flag, exp.st_rps_sps_flag,
            "slice {idx}"
        );
        assert_eq!(
            indep.num_bits_for_st_ref_pic_set_in_slice, exp.st_rps_bits,
            "slice {idx}"
        );
        assert_eq!(indep.num_delta_pocs_of_ref_rps_idx, 0, "slice {idx}");
        assert_eq!(
            indep.slice_temporal_mvp_enabled_flag, exp.temporal_mvp,
            "slice {idx}"
        );

        let info = tracker.process_slice(slice).unwrap();
        assert_eq!(info.pic_order_cnt_val, exp.poc_val, "slice {idx}");
        assert_eq!(
            info.rps.poc_st_curr_before, exp.st_curr_before,
            "slice {idx} PocStCurrBefore"
        );
        assert_eq!(
            info.rps.poc_st_curr_after, exp.st_curr_after,
            "slice {idx} PocStCurrAfter"
        );
        assert_eq!(info.rps.poc_st_foll, exp.st_foll, "slice {idx} PocStFoll");
        assert!(info.rps.poc_lt_curr.is_empty(), "slice {idx}");
        assert!(info.rps.poc_lt_foll.is_empty(), "slice {idx}");
        assert!(
            !info.skip_rasl,
            "slice {idx} should not be skipped in full decode"
        );
    }
}

#[test]
fn rbsp_extraction_and_bit_reader() {
    // Emulation-prevention removal edge cases.
    assert_eq!(
        extract_rbsp(&[0x00, 0x00, 0x03, 0x01]),
        vec![0x00, 0x00, 0x01]
    );
    assert_eq!(
        extract_rbsp(&[0x00, 0x00, 0x03, 0x03]),
        vec![0x00, 0x00, 0x03]
    );
    assert_eq!(extract_rbsp(&[0x00, 0x00, 0x03]), vec![0x00, 0x00]);
    assert_eq!(
        extract_rbsp(&[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x02]),
        vec![0x00, 0x00, 0x00, 0x00, 0x02]
    );
    assert_eq!(
        extract_rbsp(&[0x00, 0x00, 0x03, 0x00, 0x03]),
        vec![0x00, 0x00, 0x00, 0x03]
    );

    // Roundtrip u(n), ue(v), se(v), bit_position.
    let mut w = BitWriter::default();
    w.write_bits(0b10110, 5);
    w.write_ue(0);
    w.write_ue(1);
    w.write_ue(2);
    w.write_ue(74_999);
    w.write_ue(249_999);
    w.write_ue(u32::MAX - 1);
    w.write_se(0);
    w.write_se(8);
    w.write_se(-14);
    w.write_se(i32::MAX / 2);
    w.write_se(i32::MIN / 2);
    w.write_rbsp_trailing_bits();
    let rbsp = w.into_bytes();

    let mut r = BitReader::new(&rbsp);
    assert_eq!(r.bit_position(), 0);
    assert_eq!(r.read_bits(5).unwrap(), 0b10110);
    assert_eq!(r.bit_position(), 5);
    assert!(!r.is_byte_aligned());
    assert_eq!(r.read_ue().unwrap(), 0);
    assert_eq!(r.read_ue().unwrap(), 1);
    assert_eq!(r.read_ue().unwrap(), 2);
    assert_eq!(r.read_ue().unwrap(), 74_999);
    assert_eq!(r.read_ue().unwrap(), 249_999);
    assert_eq!(r.read_ue().unwrap(), u32::MAX - 1);
    assert_eq!(r.read_se().unwrap(), 0);
    assert_eq!(r.read_se().unwrap(), 8);
    assert_eq!(r.read_se().unwrap(), -14);
    assert_eq!(r.read_se().unwrap(), i32::MAX / 2);
    assert_eq!(r.read_se().unwrap(), i32::MIN / 2);
    r.read_rbsp_trailing_bits().unwrap();
    assert!(r.is_byte_aligned());
    assert_eq!(r.bits_remaining(), 0);
}

#[test]
fn fixture_main8_bframes_opengop() {
    let (parser, aus) = parse_stream_with_params(MAIN8_OPENGOP);
    assert_eq!(aus.len(), 30);

    // Verify VPS.
    let vps = parser.nal_parser().get_vps(0).expect("VPS 0 present");
    assert_eq!(vps.vps_video_parameter_set_id, 0);
    assert_eq!(vps.vps_max_sub_layers_minus1, 0);
    assert!(vps.vps_temporal_id_nesting_flag);
    assert_eq!(vps.profile_tier_level.general_profile_idc, 1); // Main
    assert!(!vps.profile_tier_level.general_tier_flag);
    assert_eq!(vps.profile_tier_level.general_level_idc, 60); // Level 2.0
    assert!(vps.profile_tier_level.general_progressive_source_flag);
    assert!(!vps.profile_tier_level.general_interlaced_source_flag);
    assert!(vps.profile_tier_level.general_frame_only_constraint_flag);
    assert!(
        vps.sub_layer_ordering_info
            .sub_layer_ordering_info_present_flag
    );
    assert_eq!(
        vps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        4
    );
    assert_eq!(vps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(vps.sub_layer_ordering_info.max_latency_increase_plus1[0], 4);

    // Verify SPS.
    let sps = parser.nal_parser().get_sps(0).expect("SPS 0 present");
    assert_eq!(sps.sps_video_parameter_set_id, 0);
    assert_eq!(sps.sps_seq_parameter_set_id, 0);
    assert_eq!(sps.sps_max_sub_layers_minus1, 0);
    assert_eq!(sps.profile_tier_level.general_profile_idc, 1);
    assert_eq!(sps.profile_tier_level.general_level_idc, 60);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.pic_width_in_luma_samples, 352);
    assert_eq!(sps.pic_height_in_luma_samples, 288);
    assert_eq!(sps.conformance_window, None);
    assert_eq!(sps.cropped_dimensions(), (352, 288));
    assert_eq!(sps.bit_depth_luma(), 8);
    assert_eq!(sps.bit_depth_chroma(), 8);
    assert_eq!(sps.log2_max_pic_order_cnt_lsb_minus4, 4);
    assert_eq!(
        sps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        4
    );
    assert_eq!(sps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(sps.sub_layer_ordering_info.max_latency_increase_plus1[0], 4);
    assert_eq!(sps.log2_min_luma_coding_block_size_minus3, 0);
    assert_eq!(sps.log2_diff_max_min_luma_coding_block_size, 3);
    assert_eq!(sps.ctb_size_y(), 64);
    assert_eq!(sps.log2_min_luma_transform_block_size_minus2, 0);
    assert_eq!(sps.log2_diff_max_min_luma_transform_block_size, 3);
    assert_eq!(sps.max_transform_hierarchy_depth_inter, 0);
    assert_eq!(sps.max_transform_hierarchy_depth_intra, 0);
    assert!(!sps.scaling_list_enabled_flag);
    assert!(!sps.amp_enabled_flag);
    assert!(sps.sample_adaptive_offset_enabled_flag);
    assert!(sps.pcm.is_none());
    assert_eq!(sps.short_term_ref_pic_sets.len(), 0);
    assert!(!sps.long_term_ref_pics_present_flag);
    assert!(sps.sps_temporal_mvp_enabled_flag);
    assert!(sps.strong_intra_smoothing_enabled_flag);

    let vui = sps.vui.as_ref().expect("VUI present");
    assert!(vui.aspect_ratio_info_present_flag);
    assert_eq!(vui.aspect_ratio_idc, 1);
    assert!(vui.video_signal_type_present_flag);
    assert_eq!(vui.video_format, 5);
    assert!(!vui.video_full_range_flag);
    assert!(!vui.colour_description_present_flag);
    assert!(vui.vui_timing_info_present_flag);
    assert_eq!(vui.vui_num_units_in_tick, 1);
    assert_eq!(vui.vui_time_scale, 30);
    assert!(!vui.vui_hrd_parameters_present_flag);

    // Verify PPS.
    let pps = parser.nal_parser().get_pps(0).expect("PPS 0 present");
    assert_eq!(pps.pps_pic_parameter_set_id, 0);
    assert_eq!(pps.pps_seq_parameter_set_id, 0);
    assert!(!pps.dependent_slice_segments_enabled_flag);
    assert!(!pps.output_flag_present_flag);
    assert_eq!(pps.num_extra_slice_header_bits, 0);
    assert!(pps.sign_data_hiding_enabled_flag);
    assert!(!pps.cabac_init_present_flag);
    assert_eq!(pps.num_ref_idx_l0_default_active_minus1, 0);
    assert_eq!(pps.num_ref_idx_l1_default_active_minus1, 0);
    assert_eq!(pps.init_qp_minus26, 0);
    assert!(pps.cu_qp_delta_enabled_flag);
    assert_eq!(pps.diff_cu_qp_delta_depth, 1);
    assert!(!pps.pps_slice_chroma_qp_offsets_present_flag);
    assert!(pps.weighted_pred_flag);
    assert!(!pps.weighted_bipred_flag);
    assert!(!pps.tiles_enabled_flag);
    assert!(pps.entropy_coding_sync_enabled_flag);
    assert!(pps.pps_loop_filter_across_slices_enabled_flag);
    assert!(!pps.deblocking_filter_control_present_flag);
    assert!(!pps.lists_modification_present_flag);
    assert!(!pps.slice_segment_header_extension_present_flag);

    // Verify first 18 slices (covers IDR, B-pyramid, open-GOP CRA at AU 12, RASL_R/RASL_N at 13..15).
    const EXPECTED: &[ExpectedSlice] = &[
        ExpectedSlice {
            nal_type: 20,
            slice_type: SliceType::I,
            poc_lsb: 0,
            st_rps_sps_flag: false,
            st_rps_bits: 0,
            temporal_mvp: false,
            poc_val: 0,
            st_curr_before: &[],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 3,
            st_rps_sps_flag: false,
            st_rps_bits: 8,
            temporal_mvp: true,
            poc_val: 3,
            st_curr_before: &[0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 2,
            st_rps_sps_flag: false,
            st_rps_bits: 12,
            temporal_mvp: true,
            poc_val: 2,
            st_curr_before: &[0],
            st_curr_after: &[3],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 1,
            st_rps_sps_flag: false,
            st_rps_bits: 12,
            temporal_mvp: true,
            poc_val: 1,
            st_curr_before: &[0],
            st_curr_after: &[2, 3],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 7,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 7,
            st_curr_before: &[3, 2, 0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 5,
            st_rps_sps_flag: false,
            st_rps_bits: 22,
            temporal_mvp: true,
            poc_val: 5,
            st_curr_before: &[3, 2, 0],
            st_curr_after: &[7],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 4,
            st_rps_sps_flag: false,
            st_rps_bits: 16,
            temporal_mvp: true,
            poc_val: 4,
            st_curr_before: &[3, 2],
            st_curr_after: &[5, 7],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 6,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 6,
            st_curr_before: &[5, 3, 2],
            st_curr_after: &[7],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 11,
            st_rps_sps_flag: false,
            st_rps_bits: 22,
            temporal_mvp: true,
            poc_val: 11,
            st_curr_before: &[7, 5, 3, 2],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 9,
            st_rps_sps_flag: false,
            st_rps_bits: 24,
            temporal_mvp: true,
            poc_val: 9,
            st_curr_before: &[7, 5, 2],
            st_curr_after: &[11],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 8,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 8,
            st_curr_before: &[7, 5],
            st_curr_after: &[9, 11],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 10,
            st_rps_sps_flag: false,
            st_rps_bits: 20,
            temporal_mvp: true,
            poc_val: 10,
            st_curr_before: &[9, 7, 5],
            st_curr_after: &[11],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 21,
            slice_type: SliceType::I,
            poc_lsb: 15,
            st_rps_sps_flag: false,
            st_rps_bits: 24,
            temporal_mvp: true,
            poc_val: 15,
            st_curr_before: &[],
            st_curr_after: &[],
            st_foll: &[11, 9, 7, 5],
        },
        ExpectedSlice {
            nal_type: 9,
            slice_type: SliceType::B,
            poc_lsb: 13,
            st_rps_sps_flag: false,
            st_rps_bits: 26,
            temporal_mvp: true,
            poc_val: 13,
            st_curr_before: &[11, 9, 5],
            st_curr_after: &[15],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 8,
            slice_type: SliceType::B,
            poc_lsb: 12,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 12,
            st_curr_before: &[11, 9],
            st_curr_after: &[13, 15],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 8,
            slice_type: SliceType::B,
            poc_lsb: 14,
            st_rps_sps_flag: false,
            st_rps_bits: 20,
            temporal_mvp: true,
            poc_val: 14,
            st_curr_before: &[13, 11, 9],
            st_curr_after: &[15],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 18,
            st_rps_sps_flag: false,
            st_rps_bits: 8,
            temporal_mvp: true,
            poc_val: 18,
            st_curr_before: &[15],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 17,
            st_rps_sps_flag: false,
            st_rps_bits: 12,
            temporal_mvp: true,
            poc_val: 17,
            st_curr_before: &[15],
            st_curr_after: &[18],
            st_foll: &[],
        },
    ];
    assert_slices_match(&aus, EXPECTED);

    // AU 12 (0-based) starts with VPS, SPS, PPS, PREFIX_SEI, CRA_NUT.
    let au12_types: Vec<u8> = aus[12]
        .nalus
        .iter()
        .map(|n| n.header.nal_unit_type.raw())
        .collect();
    assert_eq!(au12_types, vec![32, 33, 34, 39, 21]);

    // Simulate seeking directly to the CRA at AU 12 on a fresh PocRpsTracker:
    // CRA gets NoRaslOutputFlag = true, so RASL pictures at AU 13..=15 must be skipped,
    // and TRAIL_R at AU 16 must NOT be skipped.
    let mut seek_tracker = PocRpsTracker::new();
    let cra_info = seek_tracker
        .process_slice(aus[12].first_slice().unwrap())
        .unwrap();
    assert_eq!(cra_info.kind, PictureKind::Cra);
    assert!(cra_info.is_irap);
    assert!(!cra_info.is_idr);
    assert!(cra_info.no_rasl_output_flag);
    assert!(!cra_info.skip_rasl);
    assert_eq!(cra_info.pic_order_cnt_val, 15);

    for (rasl_idx, au) in aus.iter().enumerate().take(16).skip(13) {
        let info = seek_tracker
            .process_slice(au.first_slice().unwrap())
            .unwrap();
        assert_eq!(info.kind, PictureKind::Rasl);
        assert!(
            info.skip_rasl,
            "RASL at AU {rasl_idx} must be skipped after CRA seek"
        );
    }
    let trail_info = seek_tracker
        .process_slice(aus[16].first_slice().unwrap())
        .unwrap();
    assert_eq!(trail_info.kind, PictureKind::Normal);
    assert!(!trail_info.skip_rasl);
    assert_eq!(trail_info.pic_order_cnt_val, 18);
}

#[test]
fn fixture_main10() {
    let (parser, aus) = parse_stream_with_params(MAIN10);
    assert_eq!(aus.len(), 30);

    // Verify VPS.
    let vps = parser.nal_parser().get_vps(0).expect("VPS 0 present");
    assert_eq!(vps.profile_tier_level.general_profile_idc, 2); // Main10
    assert_eq!(vps.profile_tier_level.general_level_idc, 60);
    assert_eq!(
        vps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        4
    );
    assert_eq!(vps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(vps.sub_layer_ordering_info.max_latency_increase_plus1[0], 3);

    // Verify SPS.
    let sps = parser.nal_parser().get_sps(0).expect("SPS 0 present");
    assert_eq!(sps.profile_tier_level.general_profile_idc, 2);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.pic_width_in_luma_samples, 352);
    assert_eq!(sps.pic_height_in_luma_samples, 288);
    assert_eq!(sps.conformance_window, None);
    assert_eq!(sps.bit_depth_luma_minus8, 2);
    assert_eq!(sps.bit_depth_chroma_minus8, 2);
    assert_eq!(sps.bit_depth_luma(), 10);
    assert_eq!(sps.bit_depth_chroma(), 10);
    assert_eq!(sps.log2_max_pic_order_cnt_lsb_minus4, 4);
    assert_eq!(
        sps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        4
    );
    assert_eq!(sps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(sps.sub_layer_ordering_info.max_latency_increase_plus1[0], 3);
    assert_eq!(sps.short_term_ref_pic_sets.len(), 0);
    assert!(sps.sps_temporal_mvp_enabled_flag);

    // Verify PPS.
    let pps = parser.nal_parser().get_pps(0).expect("PPS 0 present");
    assert!(pps.sign_data_hiding_enabled_flag);
    assert!(pps.weighted_pred_flag);
    assert!(pps.entropy_coding_sync_enabled_flag);
    assert_eq!(pps.diff_cu_qp_delta_depth, 1);

    const EXPECTED: &[ExpectedSlice] = &[
        ExpectedSlice {
            nal_type: 20,
            slice_type: SliceType::I,
            poc_lsb: 0,
            st_rps_sps_flag: false,
            st_rps_bits: 0,
            temporal_mvp: false,
            poc_val: 0,
            st_curr_before: &[],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 2,
            st_rps_sps_flag: false,
            st_rps_bits: 8,
            temporal_mvp: true,
            poc_val: 2,
            st_curr_before: &[0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 1,
            st_rps_sps_flag: false,
            st_rps_bits: 10,
            temporal_mvp: true,
            poc_val: 1,
            st_curr_before: &[0],
            st_curr_after: &[2],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 5,
            st_rps_sps_flag: false,
            st_rps_bits: 12,
            temporal_mvp: true,
            poc_val: 5,
            st_curr_before: &[2, 0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 4,
            st_rps_sps_flag: false,
            st_rps_bits: 16,
            temporal_mvp: true,
            poc_val: 4,
            st_curr_before: &[2, 0],
            st_curr_after: &[5],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 3,
            st_rps_sps_flag: false,
            st_rps_bits: 16,
            temporal_mvp: true,
            poc_val: 3,
            st_curr_before: &[2, 0],
            st_curr_after: &[4, 5],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 6,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 6,
            st_curr_before: &[5, 4, 2, 0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 9,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 9,
            st_curr_before: &[6, 5, 4, 2],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 8,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 8,
            st_curr_before: &[6, 5, 4],
            st_curr_after: &[9],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 7,
            st_rps_sps_flag: false,
            st_rps_bits: 16,
            temporal_mvp: true,
            poc_val: 7,
            st_curr_before: &[6, 4],
            st_curr_after: &[8, 9],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 10,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 10,
            st_curr_before: &[9, 8, 6, 4],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 13,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 13,
            st_curr_before: &[10, 9, 8, 6],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 12,
            st_rps_sps_flag: false,
            st_rps_bits: 18,
            temporal_mvp: true,
            poc_val: 12,
            st_curr_before: &[10, 9, 8],
            st_curr_after: &[13],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 11,
            st_rps_sps_flag: false,
            st_rps_bits: 16,
            temporal_mvp: true,
            poc_val: 11,
            st_curr_before: &[10, 8],
            st_curr_after: &[12, 13],
            st_foll: &[],
        },
    ];
    assert_slices_match(&aus, EXPECTED);
}

#[test]
fn fixture_main8_nvenc() {
    let (parser, aus) = parse_stream_with_params(MAIN8_NVENC);
    assert_eq!(aus.len(), 30);

    // Verify VPS.
    let vps = parser.nal_parser().get_vps(0).expect("VPS 0 present");
    assert_eq!(vps.profile_tier_level.general_profile_idc, 1); // Main
    assert_eq!(vps.profile_tier_level.general_level_idc, 90); // Level 3.0
    assert_eq!(
        vps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        5
    );
    assert_eq!(vps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(vps.sub_layer_ordering_info.max_latency_increase_plus1[0], 0);

    // Verify SPS including SPS short-term RPS set 0 and VUI with HRD parameters skipped.
    let sps = parser.nal_parser().get_sps(0).expect("SPS 0 present");
    assert_eq!(sps.pic_width_in_luma_samples, 352);
    assert_eq!(sps.pic_height_in_luma_samples, 288);
    assert_eq!(sps.conformance_window, None);
    assert_eq!(sps.bit_depth_luma(), 8);
    assert_eq!(sps.bit_depth_chroma(), 8);
    assert_eq!(sps.log2_max_pic_order_cnt_lsb_minus4, 4);
    assert_eq!(
        sps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[0],
        5
    );
    assert_eq!(sps.sub_layer_ordering_info.max_num_reorder_pics[0], 2);
    assert_eq!(sps.sub_layer_ordering_info.max_latency_increase_plus1[0], 0);
    assert_eq!(sps.log2_min_luma_coding_block_size_minus3, 1);
    assert_eq!(sps.log2_diff_max_min_luma_coding_block_size, 1);
    assert_eq!(sps.ctb_size_y(), 32);
    assert_eq!(sps.max_transform_hierarchy_depth_inter, 3);
    assert_eq!(sps.max_transform_hierarchy_depth_intra, 3);
    assert!(sps.amp_enabled_flag);
    assert!(sps.sample_adaptive_offset_enabled_flag);
    assert!(!sps.sps_temporal_mvp_enabled_flag);
    assert!(!sps.strong_intra_smoothing_enabled_flag);

    // Check SPS short-term RPS set 0 derived values.
    assert_eq!(sps.short_term_ref_pic_sets.len(), 1);
    let rps0 = &sps.short_term_ref_pic_sets[0];
    assert!(!rps0.inter_ref_pic_set_prediction_flag);
    assert_eq!(rps0.num_negative_pics, 5);
    assert_eq!(rps0.num_positive_pics, 0);
    assert_eq!(rps0.negative_delta_pocs(), &[-1, -2, -3, -4, -5]);
    assert_eq!(
        rps0.negative_used_flags(),
        &[true, true, false, false, false]
    );
    assert_eq!(rps0.used_by_curr_pic_s0_mask(), 0b00011);
    assert_eq!(rps0.positive_delta_pocs(), &[]);

    let vui = sps.vui.as_ref().expect("VUI present");
    assert!(vui.vui_timing_info_present_flag);
    assert_eq!(vui.vui_num_units_in_tick, 1);
    assert_eq!(vui.vui_time_scale, 30);
    assert!(vui.vui_hrd_parameters_present_flag);

    // Verify PPS.
    let pps = parser.nal_parser().get_pps(0).expect("PPS 0 present");
    assert!(!pps.sign_data_hiding_enabled_flag);
    assert!(pps.cabac_init_present_flag);
    assert_eq!(pps.num_ref_idx_l0_default_active_minus1, 1);
    assert_eq!(pps.num_ref_idx_l1_default_active_minus1, 1);
    assert!(pps.transform_skip_enabled_flag);
    assert!(pps.cu_qp_delta_enabled_flag);
    assert_eq!(pps.diff_cu_qp_delta_depth, 0);
    assert!(!pps.weighted_pred_flag);
    assert!(!pps.entropy_coding_sync_enabled_flag);
    assert!(pps.deblocking_filter_control_present_flag);
    assert!(!pps.deblocking_filter_override_enabled_flag);
    assert!(!pps.pps_deblocking_filter_disabled_flag);
    assert_eq!(pps.pps_beta_offset_div2, 0);
    assert_eq!(pps.pps_tc_offset_div2, 0);

    // Verify PREFIX_SEI is attached to the start of every AU.
    assert_eq!(
        aus[0]
            .nalus
            .iter()
            .map(|n| n.header.nal_unit_type.raw())
            .collect::<Vec<_>>(),
        vec![32, 33, 34, 39, 19]
    );
    assert_eq!(
        aus[1]
            .nalus
            .iter()
            .map(|n| n.header.nal_unit_type.raw())
            .collect::<Vec<_>>(),
        vec![39, 1]
    );
    assert_eq!(
        aus[15]
            .nalus
            .iter()
            .map(|n| n.header.nal_unit_type.raw())
            .collect::<Vec<_>>(),
        vec![32, 33, 34, 39, 19]
    );

    // Verify first 18 slices (including second IDR at AU 15 resetting POC to 0).
    const EXPECTED: &[ExpectedSlice] = &[
        ExpectedSlice {
            nal_type: 19,
            slice_type: SliceType::I,
            poc_lsb: 0,
            st_rps_sps_flag: false,
            st_rps_bits: 0,
            temporal_mvp: false,
            poc_val: 0,
            st_curr_before: &[],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 3,
            st_rps_sps_flag: false,
            st_rps_bits: 9,
            temporal_mvp: false,
            poc_val: 3,
            st_curr_before: &[0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 2,
            st_rps_sps_flag: false,
            st_rps_bits: 13,
            temporal_mvp: false,
            poc_val: 2,
            st_curr_before: &[0],
            st_curr_after: &[3],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 1,
            st_rps_sps_flag: false,
            st_rps_bits: 13,
            temporal_mvp: false,
            poc_val: 1,
            st_curr_before: &[0],
            st_curr_after: &[2, 3],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 6,
            st_rps_sps_flag: false,
            st_rps_bits: 17,
            temporal_mvp: false,
            poc_val: 6,
            st_curr_before: &[3, 2],
            st_curr_after: &[],
            st_foll: &[0],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 5,
            st_rps_sps_flag: false,
            st_rps_bits: 21,
            temporal_mvp: false,
            poc_val: 5,
            st_curr_before: &[3, 2],
            st_curr_after: &[6],
            st_foll: &[0],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 4,
            st_rps_sps_flag: false,
            st_rps_bits: 21,
            temporal_mvp: false,
            poc_val: 4,
            st_curr_before: &[3, 2],
            st_curr_after: &[5, 6],
            st_foll: &[0],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 9,
            st_rps_sps_flag: false,
            st_rps_bits: 23,
            temporal_mvp: false,
            poc_val: 9,
            st_curr_before: &[6, 5],
            st_curr_after: &[],
            st_foll: &[3, 2, 0],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 8,
            st_rps_sps_flag: false,
            st_rps_bits: 23,
            temporal_mvp: false,
            poc_val: 8,
            st_curr_before: &[6, 5],
            st_curr_after: &[9],
            st_foll: &[3, 2],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 7,
            st_rps_sps_flag: false,
            st_rps_bits: 21,
            temporal_mvp: false,
            poc_val: 7,
            st_curr_before: &[6, 5],
            st_curr_after: &[8, 9],
            st_foll: &[3],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 12,
            st_rps_sps_flag: false,
            st_rps_bits: 23,
            temporal_mvp: false,
            poc_val: 12,
            st_curr_before: &[9, 8],
            st_curr_after: &[],
            st_foll: &[6, 5, 3],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 11,
            st_rps_sps_flag: false,
            st_rps_bits: 23,
            temporal_mvp: false,
            poc_val: 11,
            st_curr_before: &[9, 8],
            st_curr_after: &[12],
            st_foll: &[6, 5],
        },
        ExpectedSlice {
            nal_type: 0,
            slice_type: SliceType::B,
            poc_lsb: 10,
            st_rps_sps_flag: false,
            st_rps_bits: 21,
            temporal_mvp: false,
            poc_val: 10,
            st_curr_before: &[9, 8],
            st_curr_after: &[11, 12],
            st_foll: &[6],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 14,
            st_rps_sps_flag: false,
            st_rps_bits: 23,
            temporal_mvp: false,
            poc_val: 14,
            st_curr_before: &[12, 11],
            st_curr_after: &[],
            st_foll: &[9, 8, 6],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 13,
            st_rps_sps_flag: false,
            st_rps_bits: 21,
            temporal_mvp: false,
            poc_val: 13,
            st_curr_before: &[12, 11],
            st_curr_after: &[14],
            st_foll: &[9, 8],
        },
        ExpectedSlice {
            nal_type: 19,
            slice_type: SliceType::I,
            poc_lsb: 0,
            st_rps_sps_flag: false,
            st_rps_bits: 0,
            temporal_mvp: false,
            poc_val: 0,
            st_curr_before: &[],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::P,
            poc_lsb: 3,
            st_rps_sps_flag: false,
            st_rps_bits: 9,
            temporal_mvp: false,
            poc_val: 3,
            st_curr_before: &[0],
            st_curr_after: &[],
            st_foll: &[],
        },
        ExpectedSlice {
            nal_type: 1,
            slice_type: SliceType::B,
            poc_lsb: 2,
            st_rps_sps_flag: false,
            st_rps_bits: 13,
            temporal_mvp: false,
            poc_val: 2,
            st_curr_before: &[0],
            st_curr_after: &[3],
            st_foll: &[],
        },
    ];
    assert_slices_match(&aus, EXPECTED);
}

#[test]
fn chunking_invariance_across_all_fixtures() {
    for stream in [MAIN8_OPENGOP, MAIN10, MAIN8_NVENC] {
        let baseline = parse_all_aus(stream, stream.len());
        assert_eq!(baseline.len(), 30);

        for chunk_size in [1, 7, 188, 1024] {
            let chunked = parse_all_aus(stream, chunk_size);
            assert_eq!(chunked.len(), baseline.len(), "chunk_size={chunk_size}");
            for (au_idx, (a, b)) in chunked.iter().zip(&baseline).enumerate() {
                assert_eq!(
                    a.nalus.len(),
                    b.nalus.len(),
                    "au={au_idx} chunk={chunk_size}"
                );
                for (n_a, n_b) in a.nalus.iter().zip(&b.nalus) {
                    assert_eq!(n_a.header, n_b.header);
                    assert_eq!(n_a.raw_bytes, n_b.raw_bytes);
                }
                let (bs_a, off_a) = a.slice_bitstream_and_offsets();
                let (bs_b, off_b) = b.slice_bitstream_and_offsets();
                assert_eq!(bs_a, bs_b);
                assert_eq!(off_a, off_b);
                assert_eq!(off_a, vec![0]);
                assert!(bs_a.starts_with(&[0, 0, 0, 1]));
            }
        }
    }
}

#[test]
fn inter_rps_prediction_and_num_delta_pocs_of_ref_rps_idx() {
    // Reference set 0: DeltaPocS0 = [-2, -4], UsedS0 = [true, false]; DeltaPocS1 = [+2], UsedS1 = [true]
    // NumDeltaPocs[0] = 3.
    let mut w0 = BitWriter::default();
    w0.write_ue(2); // num_negative_pics
    w0.write_ue(1); // num_positive_pics
    w0.write_ue(1); // delta_poc_s0_minus1[0] => -2
    w0.write_bit(true);
    w0.write_ue(1); // delta_poc_s0_minus1[1] => -4
    w0.write_bit(false);
    w0.write_ue(1); // delta_poc_s1_minus1[0] => +2
    w0.write_bit(true);
    let rps0_bytes = w0.into_bytes();
    let rps0 = ShortTermRefPicSet::parse(&mut BitReader::new(&rps0_bytes), 0, 2, &[], 6).unwrap();
    assert_eq!(rps0.negative_delta_pocs(), &[-2, -4]);
    assert_eq!(rps0.negative_used_flags(), &[true, false]);
    assert_eq!(rps0.positive_delta_pocs(), &[2]);
    assert_eq!(rps0.positive_used_flags(), &[true]);
    assert_eq!(rps0.num_delta_pocs(), 3);

    // Set 1 (in SPS, st_rps_idx = 1) predicts from Set 0 with delta_rps = -1:
    // Ref entries: j=0 (-2), j=1 (-4), j=2 (+2), j=3 (0).
    // Shifted by -1: j=0 -> -3, j=1 -> -5, j=2 -> +1, j=3 -> -1.
    // Flags:
    //   j=0 (-3): used=1 (use_delta inferred 1)
    //   j=1 (-5): used=0, use_delta=0 (dropped)
    //   j=2 (+1): used=1 (use_delta inferred 1)
    //   j=3 (-1): used=0, use_delta=1 (kept in S0 as unused)
    // Expected S0 (decreasing): [-1 (unused), -3 (used)]; S1 (increasing): [+1 (used)].
    let mut w1 = BitWriter::default();
    w1.write_bit(true); // inter_ref_pic_set_prediction_flag = 1
    w1.write_bit(true); // delta_rps_sign = 1 (negative)
    w1.write_ue(0); // abs_delta_rps_minus1 = 0 => deltaRps = -1
    w1.write_bit(true); // j=0: used=1
    w1.write_bit(false); // j=1: used=0
    w1.write_bit(false); // j=1: use_delta=0
    w1.write_bit(true); // j=2: used=1
    w1.write_bit(false); // j=3: used=0
    w1.write_bit(true); // j=3: use_delta=1
    let rps1_bytes = w1.into_bytes();
    let rps1 = ShortTermRefPicSet::parse(
        &mut BitReader::new(&rps1_bytes),
        1,
        2,
        std::slice::from_ref(&rps0),
        6,
    )
    .unwrap();
    assert!(rps1.inter_ref_pic_set_prediction_flag);
    assert_eq!(rps1.num_delta_pocs_of_ref_rps_idx, 3);
    assert_eq!(rps1.negative_delta_pocs(), &[-1, -3]);
    assert_eq!(rps1.negative_used_flags(), &[false, true]);
    assert_eq!(rps1.positive_delta_pocs(), &[1]);
    assert_eq!(rps1.positive_used_flags(), &[true]);

    // Inline slice RPS (st_rps_idx = 2 = num_short_term_ref_pic_sets) predicting from Set 0
    // via delta_idx_minus1 = 1 (ref_rps_idx = 2 - (1 + 1) = 0), delta_rps = +3:
    // Shifted by +3: j=0 (-2+3=+1), j=1 (-4+3=-1), j=2 (+2+3=+5), j=3 (0+3=+3).
    // All used = 1 => S0: [-1], S1 (increasing): [+1, +3, +5].
    let mut sps = parse_stream_with_params(MAIN8_OPENGOP)
        .0
        .nal_parser()
        .get_sps(0)
        .unwrap()
        .as_ref()
        .clone();
    sps.short_term_ref_pic_sets = vec![rps0, rps1];
    let pps = parse_stream_with_params(MAIN8_OPENGOP)
        .0
        .nal_parser()
        .get_pps(0)
        .unwrap()
        .clone();
    let sps = Arc::new(sps);

    let mut ws = BitWriter::default();
    ws.write_bit(true); // first_slice_segment_in_pic_flag
    ws.write_ue(0); // slice_pic_parameter_set_id
    ws.write_ue(0); // slice_type = B
    ws.write_bits(10, 8); // slice_pic_order_cnt_lsb = 10
    ws.write_bit(false); // short_term_ref_pic_set_sps_flag = 0 (inline)
    let st_start = ws.bit_len;
    ws.write_bit(true); // inter_ref_pic_set_prediction_flag = 1
    ws.write_ue(1); // delta_idx_minus1 = 1 -> RefRpsIdx = 0
    ws.write_bit(false); // delta_rps_sign = 0 (positive)
    ws.write_ue(2); // abs_delta_rps_minus1 = 2 => deltaRps = +3
    ws.write_bit(true); // j=0
    ws.write_bit(true); // j=1
    ws.write_bit(true); // j=2
    ws.write_bit(true); // j=3
    let st_bits = (ws.bit_len - st_start) as u16;
    ws.write_bit(true); // slice_temporal_mvp_enabled_flag
    ws.write_rbsp_trailing_bits();

    let hdr = NalUnitHeader {
        nal_unit_type: NalUnitType::TrailR,
        nuh_layer_id: 0,
        temporal_id: 0,
    };
    let (sh, _, _) = SliceSegmentHeader::parse(
        hdr,
        &ws.into_bytes(),
        |_| Some(Arc::clone(&pps)),
        |_| Some(Arc::clone(&sps)),
    )
    .unwrap();
    let indep = sh.independent.as_ref().unwrap();
    assert_eq!(indep.num_bits_for_st_ref_pic_set_in_slice, st_bits);
    assert_eq!(indep.num_delta_pocs_of_ref_rps_idx, 3);
    let active = indep.short_term_ref_pic_set.as_ref().unwrap();
    assert_eq!(active.negative_delta_pocs(), &[-1]);
    assert_eq!(active.positive_delta_pocs(), &[1, 3, 5]);

    // Also test short_term_ref_pic_set_sps_flag = 1 selecting SPS index 1:
    // NumBitsForSTRefPicSetInSlice and NumDeltaPocsOfRefRpsIdx must both be 0.
    let mut ws2 = BitWriter::default();
    ws2.write_bit(true); // first_slice_segment_in_pic_flag
    ws2.write_ue(0); // pps_id
    ws2.write_ue(0); // B
    ws2.write_bits(11, 8); // poc_lsb
    ws2.write_bit(true); // short_term_ref_pic_set_sps_flag = 1
    ws2.write_bits(1, 1); // short_term_ref_pic_set_idx = 1 (ceil(log2(2)) = 1 bit)
    ws2.write_bit(false); // slice_temporal_mvp_enabled_flag
    ws2.write_rbsp_trailing_bits();

    let (sh2, _, _) = SliceSegmentHeader::parse(
        hdr,
        &ws2.into_bytes(),
        |_| Some(Arc::clone(&pps)),
        |_| Some(Arc::clone(&sps)),
    )
    .unwrap();
    let indep2 = sh2.independent.as_ref().unwrap();
    assert!(indep2.short_term_ref_pic_set_sps_flag);
    assert_eq!(indep2.short_term_ref_pic_set_idx, Some(1));
    assert_eq!(indep2.num_bits_for_st_ref_pic_set_in_slice, 0);
    assert_eq!(indep2.num_delta_pocs_of_ref_rps_idx, 0);
    assert_eq!(
        indep2
            .short_term_ref_pic_set
            .as_ref()
            .unwrap()
            .negative_delta_pocs(),
        &[-1, -3]
    );
}

#[test]
fn inline_st_rps_bit_count_excludes_emulation_prevention_bytes() {
    let (parser, _) = parse_stream_with_params(MAIN8_OPENGOP);
    let sps = parser.nal_parser().get_sps(0).unwrap().clone();
    let pps = parser.nal_parser().get_pps(0).unwrap().clone();

    // Craft an inline RPS with two negative pics whose delta_poc_s0_minus1 values
    // are both 32767 (ue(v) = 15 leading zeros + 1 + 15 trailing zeros) and
    // used_by_curr_pic_s0_flag[0] = 0. That creates 31 consecutive zero bits inside
    // st_ref_pic_set, guaranteeing >= 3 consecutive 0x00 RBSP bytes so emulation
    // prevention inserts at least one 0x03 byte inside st_ref_pic_set.
    let mut w = BitWriter::default();
    w.write_bit(true); // first_slice_segment_in_pic_flag
    w.write_ue(0); // slice_pic_parameter_set_id
    w.write_ue(1); // slice_type = P
    w.write_bits(0, 8); // slice_pic_order_cnt_lsb = 0
    w.write_bit(false); // short_term_ref_pic_set_sps_flag = 0
    let st_start = w.bit_len;
    w.write_ue(2); // num_negative_pics = 2
    w.write_ue(0); // num_positive_pics = 0
    w.write_ue(32_767); // 15 zeros + 1 + 15 zeros
    w.write_bit(false); // used_by_curr_pic_s0_flag[0] = 0 (31 consecutive zero bits follow!)
    w.write_ue(32_767); // 15 zeros + 1 + 15 zeros
    w.write_bit(true); // used_by_curr_pic_s0_flag[1] = 1
    let expected_rbsp_bits = (w.bit_len - st_start) as u16;
    w.write_bit(true); // slice_temporal_mvp_enabled_flag
    w.write_rbsp_trailing_bits();
    let rbsp = w.into_bytes();

    // Add emulation prevention bytes and verify at least one 0x03 was inserted.
    let ebsp = insert_emulation_prevention(&rbsp);
    assert!(
        ebsp.len() > rbsp.len(),
        "test payload must contain an emulation-prevention 0x03 byte"
    );

    let extracted = extract_rbsp(&ebsp);
    assert_eq!(extracted, rbsp);

    let hdr = NalUnitHeader {
        nal_unit_type: NalUnitType::TrailR,
        nuh_layer_id: 0,
        temporal_id: 0,
    };
    let (sh, _, _) = SliceSegmentHeader::parse(
        hdr,
        &extracted,
        |_| Some(Arc::clone(&pps)),
        |_| Some(Arc::clone(&sps)),
    )
    .unwrap();
    let indep = sh.independent.unwrap();
    assert_eq!(
        indep.num_bits_for_st_ref_pic_set_in_slice,
        expected_rbsp_bits
    );
    assert_eq!(
        indep.short_term_ref_pic_set.unwrap().negative_delta_pocs(),
        &[-32_768, -65_536]
    );
}

#[test]
fn scaling_lists_default_explicit_and_prediction() {
    let default = ScalingLists::default_lists();
    assert_eq!(default.scaling_list_4x4[0], DEFAULT_SCALING_LIST_4X4);
    assert_eq!(default.scaling_list_8x8[0], DEFAULT_SCALING_LIST_8X8_INTRA);
    assert_eq!(default.scaling_list_8x8[3], DEFAULT_SCALING_LIST_8X8_INTER);
    assert_eq!(
        default.scaling_list_32x32[0],
        DEFAULT_SCALING_LIST_8X8_INTRA
    );
    assert_eq!(
        default.scaling_list_32x32[1],
        DEFAULT_SCALING_LIST_8X8_INTER
    );
    assert_eq!(default.scaling_list_dc_coef_16x16, [16; 6]);
    assert_eq!(default.scaling_list_dc_coef_32x32, [16; 2]);

    // Build custom scaling_list_data():
    // - sizeId=0 (4x4): matrix 0 explicit (first coef = 8 + 4 = 12, then delta 0 => all 12),
    //   matrix 1 predicts from matrix 0 (delta = 1), matrices 2..5 use default (delta = 0).
    // - sizeId=1 (8x8): all default (pred=0, delta=0).
    // - sizeId=2 (16x16): matrix 0 explicit with dc_coef_minus8 = 12 (DC = 20), first delta = +2 (coef = 22),
    //   rest delta = 0 (all 22); matrix 1 predicts from matrix 0 (delta = 1); matrices 2..5 default.
    // - sizeId=3 (32x32): matrix 0 explicit with dc_coef_minus8 = 24 (DC = 32), all delta = 0 (all 32);
    //   matrix 3 predicts from matrix 0 (delta = 1, copies 32x32[0] and DC = 32!).
    let mut w = BitWriter::default();
    // sizeId = 0
    w.write_bit(true); // matrix 0 explicit
    w.write_se(4); // 8 + 4 = 12
    for _ in 1..16 {
        w.write_se(0);
    }
    w.write_bit(false); // matrix 1 predicted from matrix 0
    w.write_ue(1);
    for _ in 2..6 {
        w.write_bit(false);
        w.write_ue(0); // default
    }
    // sizeId = 1
    for _ in 0..6 {
        w.write_bit(false);
        w.write_ue(0);
    }
    // sizeId = 2
    w.write_bit(true); // matrix 0 explicit
    w.write_se(12); // dc_coef = 20
    w.write_se(2); // coef[0] = 22
    for _ in 1..64 {
        w.write_se(0);
    }
    w.write_bit(false); // matrix 1 predicted from matrix 0
    w.write_ue(1);
    for _ in 2..6 {
        w.write_bit(false);
        w.write_ue(0);
    }
    // sizeId = 3 (matrixId = 0, 3)
    w.write_bit(true); // matrix 0 explicit
    w.write_se(24); // dc_coef = 32
    for _ in 0..64 {
        w.write_se(0);
    }
    w.write_bit(false); // matrix 3 predicted from matrix 0 (delta = 1 -> step 3!)
    w.write_ue(1);
    w.write_rbsp_trailing_bits();

    let bytes = w.into_bytes();
    let parsed = ScalingLists::parse(&mut BitReader::new(&bytes)).unwrap();
    assert_eq!(parsed.scaling_list_4x4[0], [12; 16]);
    assert_eq!(parsed.scaling_list_4x4[1], [12; 16]);
    assert_eq!(parsed.scaling_list_4x4[2], DEFAULT_SCALING_LIST_4X4);
    assert_eq!(parsed.scaling_list_8x8[0], DEFAULT_SCALING_LIST_8X8_INTRA);
    assert_eq!(parsed.scaling_list_8x8[5], DEFAULT_SCALING_LIST_8X8_INTER);
    assert_eq!(parsed.scaling_list_dc_coef_16x16[0], 20);
    assert_eq!(parsed.scaling_list_dc_coef_16x16[1], 20);
    assert_eq!(parsed.scaling_list_dc_coef_16x16[2], 16);
    assert_eq!(parsed.scaling_list_16x16[0], [22; 64]);
    assert_eq!(parsed.scaling_list_16x16[1], [22; 64]);
    assert_eq!(parsed.scaling_list_dc_coef_32x32, [32, 32]);
    assert_eq!(parsed.scaling_list_32x32[0], [32; 64]);
    assert_eq!(parsed.scaling_list_32x32[1], [32; 64]);
}

#[test]
fn poc_wraparound_long_term_msb_cycles_and_eos_cra() {
    let mut sps = parse_stream_with_params(MAIN8_OPENGOP)
        .0
        .nal_parser()
        .get_sps(0)
        .unwrap()
        .as_ref()
        .clone();
    // log2_max_pic_order_cnt_lsb_minus4 = 0 => MaxPicOrderCntLsb = 16 (easy to wrap).
    sps.log2_max_pic_order_cnt_lsb_minus4 = 0;
    sps.long_term_ref_pics_present_flag = true;
    sps.long_term_ref_pics = vec![
        LongTermRefPicSps {
            poc_lsb: 2,
            used_by_curr_pic: true,
        },
        LongTermRefPicSps {
            poc_lsb: 6,
            used_by_curr_pic: false,
        },
    ];
    let pps = parse_stream_with_params(MAIN8_OPENGOP)
        .0
        .nal_parser()
        .get_pps(0)
        .unwrap()
        .clone();
    let sps = Arc::new(sps);

    let mut tracker = PocRpsTracker::new();

    // Helper to build a minimal slice header with given poc_lsb and optional LT entries.
    let make_slice = |nal_type: NalUnitType, poc_lsb: u16, lt_entries: bool| {
        let mut w = BitWriter::default();
        w.write_bit(true); // first_slice_segment_in_pic_flag
        if nal_type.is_irap() {
            w.write_bit(false); // no_output_of_prior_pics_flag
        }
        w.write_ue(0); // pps_id
        w.write_ue(if nal_type.is_irap() { 2 } else { 1 }); // I or P
        if !nal_type.is_idr() {
            w.write_bits(u64::from(poc_lsb), 4); // 4-bit POC LSB
            w.write_bit(false); // inline st_rps
            w.write_ue(0); // 0 neg
            w.write_ue(0); // 0 pos
            if lt_entries {
                // 2 from SPS + 2 inline:
                // i=0 (SPS idx 0, lsb=2, used=true): delta_msb_present=1, cycle=1 => acc=1
                // i=1 (SPS idx 1, lsb=6, used=false): delta_msb_present=1, cycle=1 => acc=2
                // i=2 (inline lsb=4, used=true): delta_msb_present=0 => acc=0 (reset at i == num_lt_sps!)
                // i=3 (inline lsb=1, used=false): delta_msb_present=1, cycle=1 => acc=1
                w.write_ue(2); // num_long_term_sps
                w.write_ue(2); // num_long_term_pics
                // i=0
                w.write_bits(0, 1); // lt_idx_sps = 0
                w.write_bit(true); // delta_poc_msb_present_flag = 1
                w.write_ue(1); // cycle = 1
                // i=1
                w.write_bits(1, 1); // lt_idx_sps = 1
                w.write_bit(true); // delta_poc_msb_present_flag = 1
                w.write_ue(1); // cycle = 1 => acc = 2
                // i=2
                w.write_bits(4, 4); // poc_lsb_lt = 4
                w.write_bit(true); // used = 1
                w.write_bit(false); // delta_poc_msb_present_flag = 0
                // i=3
                w.write_bits(1, 4); // poc_lsb_lt = 1
                w.write_bit(false); // used = 0
                w.write_bit(true); // delta_poc_msb_present_flag = 1
                w.write_ue(1); // cycle = 1 => acc = 1
            } else {
                w.write_ue(0); // num_long_term_sps
                w.write_ue(0); // num_long_term_pics
            }
            w.write_bit(false); // slice_temporal_mvp_enabled_flag
        }
        w.write_rbsp_trailing_bits();

        let hdr = NalUnitHeader {
            nal_unit_type: nal_type,
            nuh_layer_id: 0,
            temporal_id: 0,
        };
        let (sh, _, _) = SliceSegmentHeader::parse(
            hdr,
            &w.into_bytes(),
            |_| Some(Arc::clone(&pps)),
            |_| Some(Arc::clone(&sps)),
        )
        .unwrap();
        (hdr, sh)
    };

    // IDR at POC 0.
    let (h, s) = make_slice(NalUnitType::IdrNLp, 0, false);
    assert_eq!(
        tracker
            .process_picture(h, &s, &sps)
            .unwrap()
            .pic_order_cnt_val,
        0
    );

    // TRAIL_R at lsb=6 -> POC=6 (6 - 0 = 6 <= MaxPicOrderCntLsb/2 = 8; updates prevTid0Pic).
    let (h, s) = make_slice(NalUnitType::TrailR, 6, false);
    assert_eq!(
        tracker
            .process_picture(h, &s, &sps)
            .unwrap()
            .pic_order_cnt_val,
        6
    );

    // TRAIL_R at lsb=10 -> POC=10 (updates prevTid0Pic to msb=0, lsb=10).
    let (h, s) = make_slice(NalUnitType::TrailR, 10, false);
    assert_eq!(
        tracker
            .process_picture(h, &s, &sps)
            .unwrap()
            .pic_order_cnt_val,
        10
    );

    // TRAIL_N (SLNR) at lsb=15 -> POC=15, must NOT update prevTid0Pic!
    let (h, s) = make_slice(NalUnitType::TrailN, 15, false);
    assert_eq!(
        tracker
            .process_picture(h, &s, &sps)
            .unwrap()
            .pic_order_cnt_val,
        15
    );

    // TRAIL_R at lsb=2: prev_lsb=10, 10 - 2 = 8 >= 16/2 -> wraps forward! msb=16, POC=18.
    let (h, s) = make_slice(NalUnitType::TrailR, 2, true);
    let info = tracker.process_picture(h, &s, &sps).unwrap();
    assert_eq!(info.pic_order_cnt_msb, 16);
    assert_eq!(info.pic_order_cnt_val, 18);

    // Check long-term RPS derivation with MSB cycles (msb=16, MaxPicOrderCntLsb=16):
    // i=0 (used):   16 - 1*16 + 2 = 2 (full)
    // i=1 (foll):   16 - 2*16 + 6 = -10 (full)
    // i=2 (used):   lsb-only = 4 (delta_poc_msb_present = false)
    // i=3 (foll):   16 - 1*16 + 1 = 1 (full)
    assert_eq!(
        info.rps.poc_lt_curr,
        vec![
            LongTermPoc {
                poc: 2,
                delta_poc_msb_present: true
            },
            LongTermPoc {
                poc: 4,
                delta_poc_msb_present: false
            },
        ]
    );
    assert_eq!(
        info.rps.poc_lt_foll,
        vec![
            LongTermPoc {
                poc: -10,
                delta_poc_msb_present: true
            },
            LongTermPoc {
                poc: 1,
                delta_poc_msb_present: true
            },
        ]
    );

    // TRAIL_N at lsb=14: prev_lsb=2, prev_msb=16, 14 - 2 = 12 > 8 -> wraps backward! msb=0, POC=14.
    let (h, s) = make_slice(NalUnitType::TrailN, 14, false);
    assert_eq!(
        tracker
            .process_picture(h, &s, &sps)
            .unwrap()
            .pic_order_cnt_val,
        14
    );

    // EOS followed by CRA -> NoRaslOutputFlag = true, PicOrderCntMsb resets to 0!
    tracker.notify_eos();
    let (h, s) = make_slice(NalUnitType::CraNut, 5, false);
    let cra_info = tracker.process_picture(h, &s, &sps).unwrap();
    assert!(cra_info.no_rasl_output_flag);
    assert_eq!(cra_info.pic_order_cnt_msb, 0);
    assert_eq!(cra_info.pic_order_cnt_val, 5);

    // Following RASL must be skipped, RADL must NOT be skipped.
    let (h, s) = make_slice(NalUnitType::RaslN, 4, false);
    assert!(tracker.process_picture(h, &s, &sps).unwrap().skip_rasl);
    let (h, s) = make_slice(NalUnitType::RadlR, 3, false);
    assert!(!tracker.process_picture(h, &s, &sps).unwrap().skip_rasl);
}

#[test]
fn au_splitter_multi_slice_and_trailing_nalus() {
    // Build a 2-picture stream where:
    // - Pic 1 has: VPS, SPS, PPS (dependent_slice_segments_enabled=1), Slice 0 (first=1),
    //   Slice 1 (first=0, dependent=1, addr=5), SUFFIX_SEI(40), EOS(36).
    // - Pic 2 has: AUD(35), Slice 0 (first=1).
    let (parser, _) = parse_stream_with_params(MAIN8_OPENGOP);
    let sps_raw = parser.nal_parser().get_sps(0).unwrap();
    assert_eq!(sps_raw.pic_size_in_ctbs_y(), 30); // 6x5 CTBs => 5-bit slice_segment_address

    // Extract original VPS and SPS NALs from AU 0 of MAIN8_OPENGOP.
    let orig_aus = parse_all_aus(MAIN8_OPENGOP, MAIN8_OPENGOP.len());
    let vps_nal = orig_aus[0].nalus[0].raw_bytes.clone();
    let sps_nal = orig_aus[0].nalus[1].raw_bytes.clone();

    // Build PPS with dependent_slice_segments_enabled_flag = 1.
    let mut wp = BitWriter::default();
    wp.write_ue(0); // pps_id
    wp.write_ue(0); // sps_id
    wp.write_bit(true); // dependent_slice_segments_enabled_flag = 1
    wp.write_bit(false); // output_flag_present_flag
    wp.write_bits(0, 3); // num_extra_slice_header_bits
    wp.write_bit(false); // sign_data_hiding
    wp.write_bit(false); // cabac_init
    wp.write_ue(0); // l0_default
    wp.write_ue(0); // l1_default
    wp.write_se(0); // init_qp
    wp.write_bit(false); // constrained_intra
    wp.write_bit(false); // transform_skip
    wp.write_bit(false); // cu_qp_delta
    wp.write_se(0); // cb_qp
    wp.write_se(0); // cr_qp
    wp.write_bit(false); // slice_chroma_qp
    wp.write_bit(false); // weighted_pred
    wp.write_bit(false); // weighted_bipred
    wp.write_bit(false); // transquant_bypass
    wp.write_bit(false); // tiles
    wp.write_bit(false); // entropy_coding_sync
    wp.write_bit(true); // loop_filter_across_slices
    wp.write_bit(false); // deblocking_control
    wp.write_bit(false); // pps_scaling_list
    wp.write_bit(false); // lists_modification
    wp.write_ue(0); // parallel_merge
    wp.write_bit(false); // slice_header_ext
    wp.write_bit(false); // pps_ext
    wp.write_rbsp_trailing_bits();

    let wrap_nal = |nal_type: NalUnitType, rbsp: &[u8]| -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1];
        out.extend_from_slice(&make_nal_header(nal_type, 0, 0));
        out.extend_from_slice(&insert_emulation_prevention(rbsp));
        out
    };

    let pps_nal = wrap_nal(NalUnitType::Pps, &wp.into_bytes());

    // Pic 1 Slice 0 (IDR, first=1).
    let mut ws0 = BitWriter::default();
    ws0.write_bit(true); // first=1
    ws0.write_bit(false); // no_output_of_prior_pics
    ws0.write_ue(0); // pps_id
    ws0.write_ue(2); // I
    ws0.write_rbsp_trailing_bits();
    let s0_nal = wrap_nal(NalUnitType::IdrNLp, &ws0.into_bytes());

    // Pic 1 Slice 1 (IDR, first=0, dependent=1, addr=5 in 5 bits).
    let mut ws1 = BitWriter::default();
    ws1.write_bit(false); // first=0
    ws1.write_bit(false); // no_output_of_prior_pics
    ws1.write_ue(0); // pps_id
    ws1.write_bit(true); // dependent=1
    ws1.write_bits(5, 5); // slice_segment_address = 5
    ws1.write_rbsp_trailing_bits();
    let s1_nal = wrap_nal(NalUnitType::IdrNLp, &ws1.into_bytes());

    let suffix_sei_nal = wrap_nal(NalUnitType::SuffixSei, &[0x80]);
    let eos_nal = wrap_nal(NalUnitType::Eos, &[]);
    let aud_nal = wrap_nal(NalUnitType::Aud, &[0x10]);

    // Pic 2 Slice 0 (TRAIL_R, first=1, poc_lsb=1).
    let mut ws2 = BitWriter::default();
    ws2.write_bit(true); // first=1
    ws2.write_ue(0); // pps_id
    ws2.write_ue(1); // P
    ws2.write_bits(1, 8); // poc_lsb = 1
    ws2.write_bit(false); // inline st_rps
    ws2.write_ue(0);
    ws2.write_ue(0);
    ws2.write_bit(false); // temporal_mvp
    ws2.write_rbsp_trailing_bits();
    let s2_nal = wrap_nal(NalUnitType::TrailR, &ws2.into_bytes());

    let mut stream = Vec::new();
    stream.extend_from_slice(&vps_nal);
    stream.extend_from_slice(&sps_nal);
    stream.extend_from_slice(&pps_nal);
    stream.extend_from_slice(&s0_nal);
    stream.extend_from_slice(&s1_nal);
    stream.extend_from_slice(&suffix_sei_nal);
    stream.extend_from_slice(&eos_nal);
    stream.extend_from_slice(&aud_nal);
    stream.extend_from_slice(&s2_nal);

    let aus = parse_all_aus(&stream, 13);
    assert_eq!(aus.len(), 2);

    // AU 0 has VPS, SPS, PPS, Slice 0, Slice 1, SUFFIX_SEI, EOS.
    let au0_types: Vec<u8> = aus[0]
        .nalus
        .iter()
        .map(|n| n.header.nal_unit_type.raw())
        .collect();
    assert_eq!(au0_types, vec![32, 33, 34, 20, 20, 40, 36]);
    assert!(aus[0].has_eos());

    // Verify Slice 1 is dependent with slice_segment_address = 5.
    let ParsedNaluH265::Slice(ref dep_slice) = aus[0].nalus[4].parsed else {
        panic!("expected slice");
    };
    assert!(!dep_slice.header.first_slice_segment_in_pic_flag);
    assert!(dep_slice.header.dependent_slice_segment_flag);
    assert_eq!(dep_slice.header.slice_segment_address, 5);
    assert!(dep_slice.header.independent.is_none());

    // Verify slice bitstream concatenation and offsets for Vulkan.
    let (bs, offsets) = aus[0].slice_bitstream_and_offsets();
    assert_eq!(offsets, vec![0, s0_nal.len() as u32]);
    assert_eq!(bs.len(), s0_nal.len() + s1_nal.len());
    assert_eq!(&bs[..s0_nal.len()], s0_nal.as_slice());
    assert_eq!(&bs[s0_nal.len()..], s1_nal.as_slice());

    // AU 1 starts with AUD followed by TRAIL_R.
    let au1_types: Vec<u8> = aus[1]
        .nalus
        .iter()
        .map(|n| n.header.nal_unit_type.raw())
        .collect();
    assert_eq!(au1_types, vec![35, 1]);
}

#[test]
fn malformed_inputs_return_errors_without_panicking() {
    // 1. NAL header errors.
    assert!(matches!(
        NalUnitHeader::parse(&[]),
        Err(ParserErrorH265::InvalidNalHeader(_))
    ));
    assert!(matches!(
        NalUnitHeader::parse(&[0x40]),
        Err(ParserErrorH265::InvalidNalHeader(_))
    ));
    assert!(matches!(
        NalUnitHeader::parse(&[0xC0, 0x01]), // forbidden_zero_bit = 1
        Err(ParserErrorH265::InvalidNalHeader(_))
    ));
    assert!(matches!(
        NalUnitHeader::parse(&[0x40, 0x00]), // nuh_temporal_id_plus1 = 0
        Err(ParserErrorH265::InvalidNalHeader(_))
    ));

    // 2. Truncated SPS: every proper prefix of a real SPS RBSP must return Err, never panic.
    let orig_aus = parse_all_aus(MAIN8_NVENC, MAIN8_NVENC.len());
    let sps_rbsp = extract_rbsp(&orig_aus[0].nalus[1].raw_bytes[6..]);
    assert!(Sps::parse(&sps_rbsp).is_ok());
    for len in 0..sps_rbsp.len() {
        assert!(
            Sps::parse(&sps_rbsp[..len]).is_err(),
            "truncated SPS of length {len} unexpectedly succeeded"
        );
    }

    // 3. Truncated VPS & PPS.
    let vps_rbsp = extract_rbsp(&orig_aus[0].nalus[0].raw_bytes[6..]);
    for len in 0..vps_rbsp.len() {
        assert!(Vps::parse(&vps_rbsp[..len]).is_err());
    }
    let pps_rbsp = extract_rbsp(&orig_aus[0].nalus[2].raw_bytes[6..]);
    for len in 0..pps_rbsp.len() {
        assert!(Pps::parse(&pps_rbsp[..len]).is_err());
    }

    // 4. Absurd ue(v) (all zeros -> ExpGolombOverflow).
    let zeros = [0u8; 32];
    assert_eq!(
        BitReader::new(&zeros).read_ue(),
        Err(BitstreamError::ExpGolombOverflow)
    );
    assert!(matches!(
        Pps::parse(&zeros),
        Err(ParserErrorH265::Bitstream(
            BitstreamError::ExpGolombOverflow
        ))
    ));

    // 5. Out-of-bounds sps_max_sub_layers_minus1 = 7.
    let mut w = BitWriter::default();
    w.write_bits(0, 4); // vps_id
    w.write_bits(7, 3); // sps_max_sub_layers_minus1 = 7 (max is 6)
    w.write_bit(true);
    assert!(matches!(
        Sps::parse(&w.into_bytes()),
        Err(ParserErrorH265::OutOfRange {
            field: "sps_max_sub_layers_minus1",
            ..
        })
    ));

    // 6. num_extra_slice_header_bits = 7 in PPS is permitted by ITU-T H.265 §7.4.3.3.1
    // (decoders shall allow all 3-bit values 0..=7) and skipped in slice headers.
    let mut wp = BitWriter::default();
    wp.write_ue(0); // pps_id
    wp.write_ue(0); // sps_id
    wp.write_bit(false); // dependent
    wp.write_bit(false); // output_flag
    wp.write_bits(7, 3); // num_extra_slice_header_bits = 7
    wp.write_bit(false); // sign_data_hiding
    wp.write_bit(false); // cabac_init
    wp.write_ue(0); // l0_default
    wp.write_ue(0); // l1_default
    wp.write_se(0); // init_qp
    wp.write_bit(false); // constrained_intra
    wp.write_bit(false); // transform_skip
    wp.write_bit(false); // cu_qp_delta
    wp.write_se(0); // cb_qp
    wp.write_se(0); // cr_qp
    wp.write_bit(false); // slice_chroma_qp
    wp.write_bit(false); // weighted_pred
    wp.write_bit(false); // weighted_bipred
    wp.write_bit(false); // transquant_bypass
    wp.write_bit(false); // tiles
    wp.write_bit(false); // entropy_coding_sync
    wp.write_bit(true); // loop_filter_across_slices
    wp.write_bit(false); // deblocking_control
    wp.write_bit(false); // pps_scaling_list
    wp.write_bit(false); // lists_modification
    wp.write_ue(0); // parallel_merge
    wp.write_bit(false); // slice_header_ext
    wp.write_bit(false); // pps_ext
    wp.write_rbsp_trailing_bits();
    let pps_extra = Arc::new(Pps::parse(&wp.into_bytes()).unwrap());
    assert_eq!(pps_extra.num_extra_slice_header_bits, 7);

    let sps0 = parse_stream_with_params(MAIN8_OPENGOP)
        .0
        .nal_parser()
        .get_sps(0)
        .unwrap()
        .clone();
    let mut ws_extra = BitWriter::default();
    ws_extra.write_bit(true); // first_slice_segment_in_pic_flag
    ws_extra.write_bit(false); // no_output_of_prior_pics_flag
    ws_extra.write_ue(0); // pps_id
    ws_extra.write_bits(0b1010101, 7); // 7 extra slice header bits
    ws_extra.write_ue(2); // slice_type = I
    ws_extra.write_rbsp_trailing_bits();
    let idr_hdr = NalUnitHeader {
        nal_unit_type: NalUnitType::IdrNLp,
        nuh_layer_id: 0,
        temporal_id: 0,
    };
    let (sh_extra, _, _) = SliceSegmentHeader::parse(
        idr_hdr,
        &ws_extra.into_bytes(),
        |_| Some(Arc::clone(&pps_extra)),
        |_| Some(Arc::clone(&sps0)),
    )
    .unwrap();
    assert_eq!(sh_extra.independent.unwrap().slice_type, SliceType::I);

    // 7. Absurd num_tile_columns_minus1 = 500 in PPS.
    let mut wt = BitWriter::default();
    wt.write_ue(0);
    wt.write_ue(0);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_bits(0, 3);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_ue(0);
    wt.write_ue(0);
    wt.write_se(0);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_se(0);
    wt.write_se(0);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_bit(false);
    wt.write_bit(true); // tiles_enabled_flag = 1
    wt.write_bit(false); // entropy_coding_sync
    wt.write_ue(500); // num_tile_columns_minus1 = 500 (max is 19)
    wt.write_rbsp_trailing_bits();
    assert!(matches!(
        Pps::parse(&wt.into_bytes()),
        Err(ParserErrorH265::OutOfRange {
            field: "num_tile_columns_minus1",
            ..
        })
    ));

    // 8. Slice referencing unknown PPS returns UnknownPps error.
    let mut ws = BitWriter::default();
    ws.write_bit(true);
    ws.write_ue(42);
    ws.write_rbsp_trailing_bits();
    let hdr = NalUnitHeader {
        nal_unit_type: NalUnitType::TrailR,
        nuh_layer_id: 0,
        temporal_id: 0,
    };
    assert_eq!(
        SliceSegmentHeader::parse(hdr, &ws.into_bytes(), |_| None, |_| None),
        Err(ParserErrorH265::UnknownPps(42))
    );
}

#[test]
fn sps_conformance_window_sublayers_vui_color_and_extensions() {
    // Build a synthetic SPS exercising:
    // - max_sub_layers_minus1 = 2 (with sub-layer 0 profile+level, sub-layer 1 level only)
    // - 1920x1088 with conformance window bottom_offset = 4 -> cropped 1920x1080 (4:2:0)
    // - sps_sub_layer_ordering_info_present_flag = 0 (sub-layers 0..1 inherit from sub-layer 2)
    // - VUI colour description (BT.709 = 1/1/1, full range = true)
    // - sps_range_extension flags
    let mut w = BitWriter::default();
    w.write_bits(1, 4); // sps_video_parameter_set_id = 1
    w.write_bits(2, 3); // sps_max_sub_layers_minus1 = 2
    w.write_bit(true); // sps_temporal_id_nesting_flag

    // profile_tier_level(true, 2)
    w.write_bits(0, 2); // general_profile_space
    w.write_bit(true); // general_tier_flag (High tier)
    w.write_bits(2, 5); // general_profile_idc = Main10
    w.write_bits(1 << 29, 32); // compatibility flags
    w.write_bit(true); // progressive
    w.write_bit(false); // interlaced
    w.write_bit(false); // non_packed
    w.write_bit(true); // frame_only
    w.write_bits(0, 44); // constraint low 44 bits
    w.write_bits(123, 8); // general_level_idc = 4.1
    // sub_layer_profile_present / sub_layer_level_present for i=0,1
    w.write_bit(true); // sub[0] profile
    w.write_bit(true); // sub[0] level
    w.write_bit(false); // sub[1] profile
    w.write_bit(true); // sub[1] level
    // reserved_zero_2bits for i=2..8 (6 * 2 = 12 bits)
    w.write_bits(0, 12);
    // sub[0] profile (88 bits) + level (8 bits)
    w.write_bits(0, 2);
    w.write_bit(false);
    w.write_bits(1, 5); // profile_idc = 1
    w.write_bits(0, 32);
    w.write_bits(0, 4);
    w.write_bits(0, 44);
    w.write_bits(93, 8); // sub[0] level_idc = 3.1
    // sub[1] level (8 bits)
    w.write_bits(120, 8); // sub[1] level_idc = 4.0

    w.write_ue(3); // sps_seq_parameter_set_id = 3
    w.write_ue(1); // chroma_format_idc = 1 (4:2:0)
    w.write_ue(1920); // pic_width_in_luma_samples
    w.write_ue(1088); // pic_height_in_luma_samples
    w.write_bit(true); // conformance_window_flag = 1
    w.write_ue(0); // left
    w.write_ue(0); // right
    w.write_ue(0); // top
    w.write_ue(4); // bottom (4 * SubHeightC(2) = 8 pixels -> 1080)
    w.write_ue(2); // bit_depth_luma_minus8 = 2 (10-bit)
    w.write_ue(2); // bit_depth_chroma_minus8 = 2 (10-bit)
    w.write_ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4
    w.write_bit(false); // sps_sub_layer_ordering_info_present_flag = 0 (only sub-layer 2 coded)
    w.write_ue(5); // max_dec_pic_buffering_minus1[2] = 5
    w.write_ue(3); // max_num_reorder_pics[2] = 3
    w.write_ue(2); // max_latency_increase_plus1[2] = 2
    w.write_ue(0); // min_cb_minus3 = 0
    w.write_ue(3); // diff_cb = 3
    w.write_ue(0); // min_tb_minus2 = 0
    w.write_ue(3); // diff_tb = 3
    w.write_ue(2); // hierarchy inter
    w.write_ue(2); // hierarchy intra
    w.write_bit(true); // scaling_list_enabled_flag = 1
    w.write_bit(false); // sps_scaling_list_data_present_flag = 0 (uses defaults)
    w.write_bit(true); // amp
    w.write_bit(true); // sao
    w.write_bit(false); // pcm
    w.write_ue(0); // num_short_term_ref_pic_sets
    w.write_bit(false); // long_term_ref_pics_present
    w.write_bit(true); // temporal_mvp
    w.write_bit(true); // strong_intra_smoothing
    w.write_bit(true); // vui_parameters_present_flag
    // VUI:
    w.write_bit(false); // aspect_ratio
    w.write_bit(false); // overscan
    w.write_bit(true); // video_signal_type_present
    w.write_bits(5, 3); // video_format
    w.write_bit(true); // video_full_range_flag = true
    w.write_bit(true); // colour_description_present_flag = true
    w.write_bits(1, 8); // colour_primaries = BT.709
    w.write_bits(1, 8); // transfer_characteristics = BT.709
    w.write_bits(1, 8); // matrix_coeffs = BT.709
    w.write_bit(false); // chroma_loc
    w.write_bit(false); // neutral_chroma
    w.write_bit(false); // field_seq
    w.write_bit(false); // frame_field_info
    w.write_bit(false); // default_display_window
    w.write_bit(false); // timing_info
    w.write_bit(false); // bitstream_restriction
    // sps_extension_present_flag = 1 with sps_range_extension_flag = 1
    w.write_bit(true);
    w.write_bit(true); // sps_range_extension_flag
    w.write_bit(false); // multilayer
    w.write_bit(false); // 3d
    w.write_bit(false); // scc
    w.write_bits(0, 4); // extension_4bits
    // 9 sps_range_extension flags
    w.write_bit(true); // transform_skip_rotation
    w.write_bit(false); // transform_skip_context
    w.write_bit(true); // implicit_rdpcm
    w.write_bit(false); // explicit_rdpcm
    w.write_bit(false); // extended_precision
    w.write_bit(true); // intra_smoothing_disabled
    w.write_bit(false); // high_precision_offsets
    w.write_bit(true); // persistent_rice_adaptation
    w.write_bit(false); // cabac_bypass_alignment
    w.write_rbsp_trailing_bits();

    let sps = Sps::parse(&w.into_bytes()).unwrap();
    assert_eq!(sps.sps_video_parameter_set_id, 1);
    assert_eq!(sps.sps_seq_parameter_set_id, 3);
    assert_eq!(sps.sps_max_sub_layers_minus1, 2);
    assert!(sps.profile_tier_level.general_tier_flag);
    assert_eq!(sps.profile_tier_level.general_level_idc, 123);
    assert_eq!(sps.profile_tier_level.sub_layers.len(), 2);
    assert_eq!(sps.profile_tier_level.sub_layers[0].profile_idc, 1);
    assert_eq!(sps.profile_tier_level.sub_layers[0].level_idc, 93);
    assert!(!sps.profile_tier_level.sub_layers[1].profile_present_flag);
    assert_eq!(sps.profile_tier_level.sub_layers[1].level_idc, 120);
    assert_eq!(sps.cropped_dimensions(), (1920, 1080));
    assert_eq!(sps.bit_depth_luma(), 10);
    // All 3 sub-layers inherited sub-layer 2 ordering info.
    assert_eq!(
        &sps.sub_layer_ordering_info.max_dec_pic_buffering_minus1[..3],
        &[5, 5, 5]
    );
    assert_eq!(
        &sps.sub_layer_ordering_info.max_num_reorder_pics[..3],
        &[3, 3, 3]
    );
    assert_eq!(
        &sps.sub_layer_ordering_info.max_latency_increase_plus1[..3],
        &[2, 2, 2]
    );
    assert_eq!(
        sps.effective_scaling_lists(),
        Some(ScalingLists::default_lists())
    );

    let vui = sps.vui.as_ref().unwrap();
    assert!(vui.video_full_range_flag);
    assert_eq!(vui.colour_primaries, 1);
    assert_eq!(vui.transfer_characteristics, 1);
    assert_eq!(vui.matrix_coeffs, 1);

    let rext = sps.sps_range_extension.as_ref().unwrap();
    assert!(rext.transform_skip_rotation_enabled_flag);
    assert!(rext.implicit_rdpcm_enabled_flag);
    assert!(rext.intra_smoothing_disabled_flag);
    assert!(rext.persistent_rice_adaptation_enabled_flag);
    assert!(!rext.cabac_bypass_alignment_enabled_flag);
}

#[test]
fn pps_tiles_deblocking_and_range_extension() {
    let mut w = BitWriter::default();
    w.write_ue(5); // pps_pic_parameter_set_id = 5
    w.write_ue(3); // pps_seq_parameter_set_id = 3
    w.write_bit(true); // dependent_slice_segments_enabled_flag
    w.write_bit(true); // output_flag_present_flag
    w.write_bits(2, 3); // num_extra_slice_header_bits = 2
    w.write_bit(true); // sign_data_hiding
    w.write_bit(true); // cabac_init_present
    w.write_ue(3); // l0_default = 3
    w.write_ue(2); // l1_default = 2
    w.write_se(-4); // init_qp_minus26 = -4
    w.write_bit(true); // constrained_intra
    w.write_bit(true); // transform_skip_enabled_flag
    w.write_bit(true); // cu_qp_delta_enabled_flag
    w.write_ue(2); // diff_cu_qp_delta_depth
    w.write_se(-2); // cb_qp_offset
    w.write_se(3); // cr_qp_offset
    w.write_bit(true); // pps_slice_chroma_qp_offsets_present_flag
    w.write_bit(true); // weighted_pred_flag
    w.write_bit(true); // weighted_bipred_flag
    w.write_bit(false); // transquant_bypass
    w.write_bit(true); // tiles_enabled_flag
    w.write_bit(false); // entropy_coding_sync
    // Tiles: 3 columns, 2 rows, non-uniform
    w.write_ue(2); // num_tile_columns_minus1 = 2
    w.write_ue(1); // num_tile_rows_minus1 = 1
    w.write_bit(false); // uniform_spacing_flag = 0
    w.write_ue(9); // column_width_minus1[0]
    w.write_ue(10); // column_width_minus1[1]
    w.write_ue(7); // row_height_minus1[0]
    w.write_bit(false); // loop_filter_across_tiles_enabled_flag
    w.write_bit(false); // pps_loop_filter_across_slices_enabled_flag
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(true); // deblocking_filter_override_enabled_flag
    w.write_bit(false); // pps_deblocking_filter_disabled_flag
    w.write_se(-2); // pps_beta_offset_div2
    w.write_se(4); // pps_tc_offset_div2
    w.write_bit(false); // pps_scaling_list_data_present_flag
    w.write_bit(true); // lists_modification_present_flag
    w.write_ue(1); // log2_parallel_merge_level_minus2
    w.write_bit(true); // slice_segment_header_extension_present_flag
    // pps_extension_present_flag = 1, pps_range_extension_flag = 1
    w.write_bit(true);
    w.write_bit(true); // range_extension
    w.write_bit(false);
    w.write_bit(false);
    w.write_bit(false);
    w.write_bits(0, 4);
    // pps_range_extension:
    w.write_ue(1); // log2_max_transform_skip_block_size_minus2
    w.write_bit(true); // cross_component_prediction_enabled_flag
    w.write_bit(true); // chroma_qp_offset_list_enabled_flag
    w.write_ue(1); // diff_cu_chroma_qp_offset_depth
    w.write_ue(1); // chroma_qp_offset_list_len_minus1 = 1 (2 entries)
    w.write_se(-5); // cb[0]
    w.write_se(5); // cr[0]
    w.write_se(2); // cb[1]
    w.write_se(-3); // cr[1]
    w.write_ue(1); // log2_sao_offset_scale_luma
    w.write_ue(2); // log2_sao_offset_scale_chroma
    w.write_rbsp_trailing_bits();

    let pps = Pps::parse(&w.into_bytes()).unwrap();
    assert_eq!(pps.pps_pic_parameter_set_id, 5);
    assert_eq!(pps.pps_seq_parameter_set_id, 3);
    assert!(pps.dependent_slice_segments_enabled_flag);
    assert!(pps.output_flag_present_flag);
    assert_eq!(pps.num_extra_slice_header_bits, 2);
    assert_eq!(pps.init_qp_minus26, -4);
    assert_eq!(pps.pps_cb_qp_offset, -2);
    assert_eq!(pps.pps_cr_qp_offset, 3);
    assert!(pps.pps_slice_chroma_qp_offsets_present_flag);
    assert!(pps.weighted_pred_flag);
    assert!(pps.weighted_bipred_flag);
    assert!(pps.tiles_enabled_flag);
    assert_eq!(pps.tiles.num_tile_columns_minus1, 2);
    assert_eq!(pps.tiles.num_tile_rows_minus1, 1);
    assert!(!pps.tiles.uniform_spacing_flag);
    assert_eq!(pps.tiles.column_width_minus1, vec![9, 10]);
    assert_eq!(pps.tiles.row_height_minus1, vec![7]);
    assert!(!pps.tiles.loop_filter_across_tiles_enabled_flag);
    assert!(pps.deblocking_filter_control_present_flag);
    assert!(pps.deblocking_filter_override_enabled_flag);
    assert_eq!(pps.pps_beta_offset_div2, -2);
    assert_eq!(pps.pps_tc_offset_div2, 4);
    assert!(pps.lists_modification_present_flag);
    assert!(pps.slice_segment_header_extension_present_flag);

    let rext = pps.pps_range_extension.as_ref().unwrap();
    assert_eq!(rext.log2_max_transform_skip_block_size_minus2, 1);
    assert!(rext.cross_component_prediction_enabled_flag);
    assert!(rext.chroma_qp_offset_list_enabled_flag);
    assert_eq!(rext.diff_cu_chroma_qp_offset_depth, 1);
    assert_eq!(rext.chroma_qp_offset_list_len_minus1, 1);
    assert_eq!(&rext.cb_qp_offset_list[..2], &[-5, 2]);
    assert_eq!(&rext.cr_qp_offset_list[..2], &[5, -3]);
    assert_eq!(rext.log2_sao_offset_scale_luma, 1);
    assert_eq!(rext.log2_sao_offset_scale_chroma, 2);
}

#[test]
fn short_term_rps_overflow_and_derived_delta_bounds() {
    // num_negative_pics = 1, num_positive_pics = u32::MAX (must not overflow usize on 32-bit).
    let mut w = BitWriter::default();
    w.write_ue(1); // num_negative_pics
    w.write_ue(u32::MAX - 1); // huge num_positive_pics
    let bytes = w.into_bytes();
    assert!(matches!(
        ShortTermRefPicSet::parse(&mut BitReader::new(&bytes), 0, 1, &[], 15),
        Err(ParserErrorH265::OutOfRange {
            field: "num_positive_pics",
            ..
        })
    ));

    // Derived delta_poc_s0_minus1 > u16::MAX must return an error, never truncate to 0.
    let mut w_ref = BitWriter::default();
    w_ref.write_ue(2); // num_negative_pics
    w_ref.write_ue(2); // num_positive_pics
    w_ref.write_ue(32_767); // -32768
    w_ref.write_bit(true);
    w_ref.write_ue(32_767); // -65536
    w_ref.write_bit(true);
    w_ref.write_ue(32_767); // +32768
    w_ref.write_bit(true);
    w_ref.write_ue(32_767); // +65536
    w_ref.write_bit(true);
    let ref_bytes = w_ref.into_bytes();
    let ref_rps =
        ShortTermRefPicSet::parse(&mut BitReader::new(&ref_bytes), 0, 2, &[], 15).unwrap();

    // Shift by -32768 and keep only j=1 (-65536 - 32768 = -98304 -> diff = 98303 > u16::MAX).
    let mut w_neg = BitWriter::default();
    w_neg.write_bit(true); // inter_ref_pic_set_prediction_flag
    w_neg.write_bit(true); // delta_rps_sign = negative
    w_neg.write_ue(32_767); // abs_delta_rps_minus1 => delta_rps = -32768
    // j=0 (-32768): drop
    w_neg.write_bit(false);
    w_neg.write_bit(false);
    // j=1 (-65536): keep => d_poc = -98304
    w_neg.write_bit(true);
    // j=2 (+32768), j=3 (+65536), j=4 (0): drop
    for _ in 2..=4 {
        w_neg.write_bit(false);
        w_neg.write_bit(false);
    }
    let neg_bytes = w_neg.into_bytes();
    assert!(matches!(
        ShortTermRefPicSet::parse(
            &mut BitReader::new(&neg_bytes),
            1,
            2,
            std::slice::from_ref(&ref_rps),
            15,
        ),
        Err(ParserErrorH265::InvalidShortTermRps(_))
    ));

    // Shift by +32768 and keep only j=3 (+65536 + 32768 = +98304 -> diff = 98303 > u16::MAX).
    let mut w_pos = BitWriter::default();
    w_pos.write_bit(true); // inter_ref_pic_set_prediction_flag
    w_pos.write_bit(false); // delta_rps_sign = positive
    w_pos.write_ue(32_767); // delta_rps = +32768
    // j=0, j=1, j=2: drop
    for _ in 0..3 {
        w_pos.write_bit(false);
        w_pos.write_bit(false);
    }
    // j=3 (+65536): keep => d_poc = +98304
    w_pos.write_bit(true);
    // j=4 (0): drop
    w_pos.write_bit(false);
    w_pos.write_bit(false);
    let pos_bytes = w_pos.into_bytes();
    assert!(matches!(
        ShortTermRefPicSet::parse(&mut BitReader::new(&pos_bytes), 1, 2, &[ref_rps], 15),
        Err(ParserErrorH265::InvalidShortTermRps(_))
    ));
}

#[test]
fn au_splitter_layer_id_filtering_and_flush_clears_non_vcl() {
    let orig_aus = parse_all_aus(MAIN8_OPENGOP, MAIN8_OPENGOP.len());
    let vps_nal = orig_aus[0].nalus[0].raw_bytes.clone();
    let sps_nal = orig_aus[0].nalus[1].raw_bytes.clone();

    // PPS with dependent_slice_segments_enabled_flag = 1 so we can have a 2-slice base picture.
    let mut wp = BitWriter::default();
    wp.write_ue(0);
    wp.write_ue(0);
    wp.write_bit(true); // dependent_slice_segments_enabled_flag
    wp.write_bit(false);
    wp.write_bits(0, 3);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_ue(0);
    wp.write_ue(0);
    wp.write_se(0);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_se(0);
    wp.write_se(0);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(true);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_ue(0);
    wp.write_bit(false);
    wp.write_bit(false);
    wp.write_rbsp_trailing_bits();

    let wrap_nal = |nal_type: NalUnitType, layer_id: u8, rbsp: &[u8]| -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1];
        out.extend_from_slice(&make_nal_header(nal_type, layer_id, 0));
        out.extend_from_slice(&insert_emulation_prevention(rbsp));
        out
    };

    let pps_nal = wrap_nal(NalUnitType::Pps, 0, &wp.into_bytes());

    // Base-layer IDR slice 0 (first=1) and slice 1 (first=0, dependent=1, addr=1).
    let mut ws0 = BitWriter::default();
    ws0.write_bit(true);
    ws0.write_bit(false);
    ws0.write_ue(0);
    ws0.write_ue(2);
    ws0.write_rbsp_trailing_bits();
    let s0_nal = wrap_nal(NalUnitType::IdrNLp, 0, &ws0.into_bytes());

    let mut ws1 = BitWriter::default();
    ws1.write_bit(false);
    ws1.write_bit(false);
    ws1.write_ue(0);
    ws1.write_bit(true);
    ws1.write_bits(1, 5);
    ws1.write_rbsp_trailing_bits();
    let s1_nal = wrap_nal(NalUnitType::IdrNLp, 0, &ws1.into_bytes());

    // Non-base-layer slice (nuh_layer_id = 1) with arbitrary garbage payload and non-base AUD.
    let enh_slice_nal = wrap_nal(NalUnitType::TrailR, 1, &[0xFF, 0x00, 0xAA]);
    let enh_aud_nal = wrap_nal(NalUnitType::Aud, 1, &[0x10]);
    let base_aud_nal = wrap_nal(NalUnitType::Aud, 0, &[0x10]);
    let prefix_sei_nal = wrap_nal(NalUnitType::PrefixSei, 0, &[0x80]);

    // 1. flush() without VCL must clear buffered non-VCL NALUs so they don't leak into the next AU.
    let mut parser = ParserH265::new(ParserOptionsH265::default());
    let mut pre_flush = Vec::new();
    pre_flush.extend_from_slice(&base_aud_nal);
    pre_flush.extend_from_slice(&prefix_sei_nal);
    assert!(parser.parse(&pre_flush, None).unwrap().is_empty());
    assert!(parser.flush().unwrap().is_empty());

    // 2. Feed VPS, SPS, PPS, slice 0, non-base AUD (layer 1), non-base slice (layer 1), slice 1,
    //    then base AUD (layer 0), then a second IDR.
    //    The non-base AUD and non-base slice must NOT split AU 0, and non-base slice must be Other.
    let mut stream = Vec::new();
    stream.extend_from_slice(&vps_nal);
    stream.extend_from_slice(&sps_nal);
    stream.extend_from_slice(&pps_nal);
    stream.extend_from_slice(&s0_nal);
    stream.extend_from_slice(&enh_aud_nal);
    stream.extend_from_slice(&enh_slice_nal);
    stream.extend_from_slice(&s1_nal);
    stream.extend_from_slice(&base_aud_nal);
    stream.extend_from_slice(&s0_nal);

    let mut aus = parser.parse(&stream, None).unwrap();
    aus.extend(parser.flush().unwrap());
    assert_eq!(aus.len(), 2);

    // AU 0 must start with VPS (no leaked pre-flush AUD/SEI) and contain both base slices only.
    assert_eq!(aus[0].nalus[0].header.nal_unit_type, NalUnitType::Vps);
    assert_eq!(aus[0].slices().count(), 2);
    assert!(aus[0].nalus.iter().any(|n| {
        n.header.nuh_layer_id == 1 && matches!(n.parsed, ParsedNaluH265::Other(NalUnitType::TrailR))
    }));

    // AU 1 starts at the layer-0 AUD.
    assert_eq!(aus[1].nalus[0].header.nal_unit_type, NalUnitType::Aud);
    assert_eq!(aus[1].nalus[0].header.nuh_layer_id, 0);
    assert_eq!(aus[1].slices().count(), 1);
}

#[test]
fn poc_rps_sublayer_non_reference_classification() {
    let (parser, _) = parse_stream_with_params(MAIN8_OPENGOP);
    let mut sps = parser.nal_parser().get_sps(0).unwrap().as_ref().clone();
    let pps = parser.nal_parser().get_pps(0).unwrap().clone();

    sps.sps_max_sub_layers_minus1 = 2;
    let sps = Arc::new(sps);

    let make_non_idr = |nal_type: NalUnitType, temporal_id: u8, poc_lsb: u16| {
        let mut w = BitWriter::default();
        w.write_bit(true); // first_slice_segment_in_pic_flag
        w.write_ue(0); // pps_id
        w.write_ue(0); // B-slice
        w.write_bits(u64::from(poc_lsb), 8);
        w.write_bit(false); // inline st_rps
        w.write_ue(0);
        w.write_ue(0);
        w.write_bit(false); // temporal_mvp
        w.write_rbsp_trailing_bits();

        let hdr = NalUnitHeader {
            nal_unit_type: nal_type,
            nuh_layer_id: 0,
            temporal_id,
        };
        let (sh, _, _) = SliceSegmentHeader::parse(
            hdr,
            &w.into_bytes(),
            |_| Some(Arc::clone(&pps)),
            |_| Some(Arc::clone(&sps)),
        )
        .unwrap();
        (hdr, sh)
    };

    let mut tracker = PocRpsTracker::new();
    // SLNR at temporal_id < sps_max_sub_layers_minus1 (2) is still a reference picture.
    let (h, s) = make_non_idr(NalUnitType::TrailN, 0, 1);
    assert!(tracker.process_picture(h, &s, &sps).unwrap().is_reference);
    let (h, s) = make_non_idr(NalUnitType::TrailN, 1, 2);
    assert!(tracker.process_picture(h, &s, &sps).unwrap().is_reference);
    let (h, s) = make_non_idr(NalUnitType::RadlN, 1, 3);
    assert!(tracker.process_picture(h, &s, &sps).unwrap().is_reference);

    // SLNR at temporal_id == sps_max_sub_layers_minus1 (2) is non-reference.
    let (h, s) = make_non_idr(NalUnitType::TrailN, 2, 4);
    assert!(!tracker.process_picture(h, &s, &sps).unwrap().is_reference);
    let (h, s) = make_non_idr(NalUnitType::RadlN, 2, 5);
    assert!(!tracker.process_picture(h, &s, &sps).unwrap().is_reference);
    let (h, s) = make_non_idr(NalUnitType::RaslN, 2, 6);
    assert!(!tracker.process_picture(h, &s, &sps).unwrap().is_reference);

    // Non-SLNR at temporal_id == sps_max_sub_layers_minus1 (2) is a reference picture.
    let (h, s) = make_non_idr(NalUnitType::TrailR, 2, 7);
    assert!(tracker.process_picture(h, &s, &sps).unwrap().is_reference);
}

#[cfg(vulkan)]
#[test]
fn reference_manager_lt_before_st_non_ref_exclusion_and_no_output_of_prior_pics() {
    use crate::{
        device::CorruptedStateHandling,
        parser::{
            h265::{
                au_splitter::NaluH265,
                reference_manager::{DecoderInstructionH265, ReferenceContextH265},
                slice::SliceSegment,
            },
            reference_manager::ReferenceManagementError,
        },
    };

    let (parser, _) = parse_stream_with_params(MAIN8_OPENGOP);
    let mut sps = parser.nal_parser().get_sps(0).unwrap().as_ref().clone();
    sps.log2_max_pic_order_cnt_lsb_minus4 = 0; // MaxPicOrderCntLsb = 16
    sps.long_term_ref_pics_present_flag = true;
    sps.long_term_ref_pics = Vec::new();
    let sps = Arc::new(sps);
    let pps = parser.nal_parser().get_pps(0).unwrap().clone();

    let make_au = |nal_type: NalUnitType,
                   temporal_id: u8,
                   no_output_prior: bool,
                   poc_lsb: u16,
                   st_neg: &[(u32, bool)],
                   lt_pics: &[(u16, bool)]|
     -> AccessUnitH265 {
        let mut w = BitWriter::default();
        w.write_bit(true); // first_slice_segment_in_pic_flag
        if nal_type.is_irap() {
            w.write_bit(no_output_prior);
        }
        w.write_ue(0); // pps_id
        w.write_ue(if nal_type.is_irap() { 2 } else { 1 }); // I or P
        if !nal_type.is_idr() {
            w.write_bits(u64::from(poc_lsb), 4);
            w.write_bit(false); // inline st_rps
            w.write_ue(st_neg.len() as u32);
            w.write_ue(0); // num_positive_pics
            for &(delta_minus1, used) in st_neg {
                w.write_ue(delta_minus1);
                w.write_bit(used);
            }
            // long_term_ref_pics (sps has 0 LT entries so num_long_term_sps is omitted).
            w.write_ue(lt_pics.len() as u32);
            for &(lt_lsb, used) in lt_pics {
                w.write_bits(u64::from(lt_lsb), 4);
                w.write_bit(used);
                w.write_bit(false); // delta_poc_msb_present_flag = 0
            }
            w.write_bit(false); // temporal_mvp
        }
        w.write_rbsp_trailing_bits();
        let rbsp = w.into_bytes();

        let header = NalUnitHeader {
            nal_unit_type: nal_type,
            nuh_layer_id: 0,
            temporal_id,
        };
        let (slice_header, pps_arc, sps_arc) = SliceSegmentHeader::parse(
            header,
            &rbsp,
            |_| Some(Arc::clone(&pps)),
            |_| Some(Arc::clone(&sps)),
        )
        .unwrap();

        let mut raw = vec![0, 0, 0, 1];
        raw.extend_from_slice(&make_nal_header(nal_type, 0, temporal_id));
        raw.extend_from_slice(&insert_emulation_prevention(&rbsp));

        AccessUnitH265 {
            nalus: vec![NaluH265 {
                header,
                parsed: ParsedNaluH265::Slice(Box::new(SliceSegment {
                    nal_header: header,
                    header: slice_header,
                    sps: sps_arc,
                    pps: pps_arc,
                })),
                raw_bytes: raw.into_boxed_slice(),
                pts: None,
            }]
            .into_boxed_slice(),
        }
    };

    // --- Test A: no_output_of_prior_pics on IRAPs ---
    let mut ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
    // IDR (NoRaslOutputFlag=1) with no_output_of_prior_pics_flag = true.
    let instrs = ctx
        .put_access_unit(make_au(NalUnitType::IdrNLp, 0, true, 0, &[], &[]))
        .unwrap();
    let DecoderInstructionH265::Decode {
        decode_info,
        reset_session,
        ..
    } = &instrs[0]
    else {
        panic!("expected Decode");
    };
    assert!(*reset_session);
    assert!(decode_info.no_output_of_prior_pics);

    // Open-GOP CRA (NoRaslOutputFlag=0) with no_output_of_prior_pics_flag = true -> must be false.
    let instrs = ctx
        .put_access_unit(make_au(NalUnitType::CraNut, 0, true, 2, &[(1, false)], &[]))
        .unwrap();
    let DecoderInstructionH265::Decode {
        decode_info,
        reset_session,
        ..
    } = &instrs[0]
    else {
        panic!("expected Decode");
    };
    assert!(!*reset_session);
    assert!(!decode_info.no_output_of_prior_pics);

    // CRA after EOS (NoRaslOutputFlag=1) with no_output_of_prior_pics_flag = true -> must be true.
    let eos_au = AccessUnitH265 {
        nalus: vec![NaluH265 {
            header: NalUnitHeader {
                nal_unit_type: NalUnitType::Eos,
                nuh_layer_id: 0,
                temporal_id: 0,
            },
            parsed: ParsedNaluH265::Other(NalUnitType::Eos),
            raw_bytes: vec![0, 0, 0, 1, 72, 1].into_boxed_slice(),
            pts: None,
        }]
        .into_boxed_slice(),
    };
    assert!(ctx.put_access_unit(eos_au).unwrap().is_empty());
    let instrs = ctx
        .put_access_unit(make_au(NalUnitType::CraNut, 0, true, 4, &[], &[]))
        .unwrap();
    let DecoderInstructionH265::Decode {
        decode_info,
        reset_session,
        ..
    } = &instrs[0]
    else {
        panic!("expected Decode");
    };
    assert!(*reset_session);
    assert!(decode_info.no_output_of_prior_pics);

    // --- Test B: Non-reference picture is not retained and emits immediate Drop ---
    let mut ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
    let _ = ctx
        .put_access_unit(make_au(NalUnitType::IdrNLp, 0, false, 0, &[], &[]))
        .unwrap();
    // TRAIL_N at temporal_id=0 (sps_max_sub_layers_minus1=0) -> non-reference!
    let instrs = ctx
        .put_access_unit(make_au(NalUnitType::TrailN, 0, false, 1, &[(0, true)], &[]))
        .unwrap();
    assert_eq!(instrs.len(), 2);
    let DecoderInstructionH265::Decode {
        decode_info,
        reference_id: non_ref_id,
        ..
    } = &instrs[0]
    else {
        panic!("expected Decode");
    };
    assert!(!decode_info.is_reference);
    assert!(!decode_info.no_output_of_prior_pics);
    let DecoderInstructionH265::Drop { reference_ids } = &instrs[1] else {
        panic!("expected immediate Drop after non-reference Decode");
    };
    assert_eq!(reference_ids, &[*non_ref_id]);

    // Attempting to reference the non-reference picture (POC 1) must fail in Strict mode.
    let err = ctx
        .put_access_unit(make_au(NalUnitType::TrailR, 0, false, 2, &[(0, true)], &[]))
        .unwrap_err();
    assert!(matches!(err, ReferenceManagementError::CorruptedState));

    // --- Test C: §8.3.2 LT resolved before ST, and LT pictures never match ST ---
    let mut ctx = ReferenceContextH265::new(CorruptedStateHandling::Tolerant);
    // POC 0 (IDR), then POC 2 (TRAIL_R, refs POC 0), then POC 4 (TRAIL_R, refs POC 2 & POC 0).
    let idr_instrs = ctx
        .put_access_unit(make_au(NalUnitType::IdrNLp, 0, false, 0, &[], &[]))
        .unwrap();
    let DecoderInstructionH265::Decode {
        reference_id: id_poc0,
        ..
    } = idr_instrs[0]
    else {
        panic!("expected Decode");
    };
    let pic2_instrs = ctx
        .put_access_unit(make_au(NalUnitType::TrailR, 0, false, 2, &[(1, true)], &[]))
        .unwrap();
    let DecoderInstructionH265::Decode {
        reference_id: id_poc2,
        ..
    } = pic2_instrs[0]
    else {
        panic!("expected Decode");
    };

    // POC 4: marks POC 2 in LtFoll AND also lists POC 2 (-2) and POC 0 (-4) in StCurrBefore.
    // §8.3.2 resolves LtFoll first (marking POC 2 long-term), so StCurrBefore must NOT match POC 2
    // (only POC 0 matches StCurrBefore), and POC 2 must be reported with used_for_long_term_reference=true.
    let pic4_instrs = ctx
        .put_access_unit(make_au(
            NalUnitType::TrailR,
            0,
            false,
            4,
            &[(1, true), (1, true)], // deltas -2 (POC 2) and -4 (POC 0)
            &[(2, false)],           // LtFoll: POC LSB 2
        ))
        .unwrap();
    let DecoderInstructionH265::Decode {
        decode_info: info4,
        reference_id: id_poc4,
        ..
    } = &pic4_instrs[0]
    else {
        panic!("expected Decode");
    };
    assert_eq!(info4.ref_pic_set_st_curr_before, vec![None, Some(id_poc0)]);
    let ref_poc2 = info4
        .reference_pictures
        .iter()
        .find(|r| r.id == id_poc2)
        .expect("POC 2 retained via LtFoll");
    assert!(ref_poc2.used_for_long_term_reference);
    let ref_poc0 = info4
        .reference_pictures
        .iter()
        .find(|r| r.id == id_poc0)
        .expect("POC 0 retained via StCurrBefore");
    assert!(!ref_poc0.used_for_long_term_reference);

    // POC 6: lists POC 2 ONLY in StCurrBefore (delta -4) and POC 4 in StCurrBefore (delta -2),
    // with NO LT entries. Because POC 2 is ALREADY marked long-term in the DPB, StCurrBefore must
    // NOT match POC 2, and POC 2 (and POC 0) must be dropped!
    let pic6_instrs = ctx
        .put_access_unit(make_au(
            NalUnitType::TrailR,
            0,
            false,
            6,
            &[(1, true), (1, true)], // deltas -2 (POC 4) and -4 (POC 2)
            &[],
        ))
        .unwrap();
    assert_eq!(pic6_instrs.len(), 2);
    let DecoderInstructionH265::Drop { reference_ids } = &pic6_instrs[0] else {
        panic!("expected Drop");
    };
    assert!(reference_ids.contains(&id_poc0));
    assert!(reference_ids.contains(&id_poc2));
    let DecoderInstructionH265::Decode {
        decode_info: info6, ..
    } = &pic6_instrs[1]
    else {
        panic!("expected Decode");
    };
    assert_eq!(info6.ref_pic_set_st_curr_before, vec![Some(*id_poc4), None]);
    assert_eq!(info6.reference_pictures.len(), 1);
    assert_eq!(info6.reference_pictures[0].id, *id_poc4);
    assert!(!info6.reference_pictures[0].used_for_long_term_reference);
}

#[test]
fn bitstream_error_is_reexported_next_to_parser_error() {
    let err: ParserErrorH265 = BitstreamError::UnexpectedEof.into();
    assert!(matches!(
        err,
        ParserErrorH265::Bitstream(BitstreamError::UnexpectedEof)
    ));
    #[cfg(supported)]
    {
        let root_err: crate::BitstreamError = BitstreamError::InvalidTrailingBits;
        let parsed: crate::ParserErrorH265 = root_err.into();
        assert!(matches!(
            parsed,
            crate::ParserErrorH265::Bitstream(crate::BitstreamError::InvalidTrailingBits)
        ));
    }
}
