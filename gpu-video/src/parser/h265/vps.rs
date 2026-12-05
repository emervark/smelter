use super::{
    ParserErrorH265,
    bitstream::BitReader,
    common::{MAX_SUB_LAYERS, ProfileTierLevel, SubLayerOrderingInfo, skip_hrd_parameters},
};

/// Maximum `vps_num_layer_sets_minus1` per ITU-T H.265 §7.4.3.1.
const MAX_VPS_NUM_LAYER_SETS_MINUS1: u32 = 1023;

/// Parsed HEVC Video Parameter Set (ITU-T H.265 §7.3.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Vps {
    pub vps_video_parameter_set_id: u8,
    pub vps_base_layer_internal_flag: bool,
    pub vps_base_layer_available_flag: bool,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub sub_layer_ordering_info: SubLayerOrderingInfo,
    pub vps_max_layer_id: u8,
    pub vps_num_layer_sets_minus1: u16,
    pub vps_timing_info_present_flag: bool,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_poc_proportional_to_timing_flag: bool,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub vps_extension_flag: bool,
}

impl Vps {
    /// Parses a VPS from an extracted RBSP slice (starting immediately after the
    /// 2-byte HEVC NAL unit header).
    pub(crate) fn parse(rbsp: &[u8]) -> Result<Self, ParserErrorH265> {
        let mut r = BitReader::new(rbsp);

        let vps_video_parameter_set_id = r.read_bits(4)? as u8;
        let vps_base_layer_internal_flag = r.read_bit()?;
        let vps_base_layer_available_flag = r.read_bit()?;
        let vps_max_layers_minus1 = r.read_bits(6)? as u8;
        let vps_max_sub_layers_minus1 = r.read_bits(3)? as u8;
        if usize::from(vps_max_sub_layers_minus1) >= MAX_SUB_LAYERS {
            return Err(ParserErrorH265::OutOfRange {
                field: "vps_max_sub_layers_minus1",
                value: i64::from(vps_max_sub_layers_minus1),
                min: 0,
                max: (MAX_SUB_LAYERS - 1) as i64,
            });
        }
        let vps_temporal_id_nesting_flag = r.read_bit()?;
        // vps_reserved_0xffff_16bits: per §7.4.3.1 decoders shall ignore its value.
        r.skip_bits(16)?;

        let profile_tier_level = ProfileTierLevel::parse(&mut r, true, vps_max_sub_layers_minus1)?;
        let sub_layer_ordering_info =
            SubLayerOrderingInfo::parse(&mut r, vps_max_sub_layers_minus1)?;

        let vps_max_layer_id = r.read_bits(6)? as u8;
        let vps_num_layer_sets_minus1 = r.read_ue()?;
        if vps_num_layer_sets_minus1 > MAX_VPS_NUM_LAYER_SETS_MINUS1 {
            return Err(ParserErrorH265::OutOfRange {
                field: "vps_num_layer_sets_minus1",
                value: i64::from(vps_num_layer_sets_minus1),
                min: 0,
                max: i64::from(MAX_VPS_NUM_LAYER_SETS_MINUS1),
            });
        }

        let layer_id_bits = usize::from(vps_max_layer_id) + 1;
        for _ in 1..=vps_num_layer_sets_minus1 {
            // layer_id_included_flag[i][0..=vps_max_layer_id]
            r.skip_bits(layer_id_bits)?;
        }

        let vps_timing_info_present_flag = r.read_bit()?;
        let mut vps_num_units_in_tick = 0u32;
        let mut vps_time_scale = 0u32;
        let mut vps_poc_proportional_to_timing_flag = false;
        let mut vps_num_ticks_poc_diff_one_minus1 = 0u32;

        if vps_timing_info_present_flag {
            vps_num_units_in_tick = r.read_bits(32)?;
            vps_time_scale = r.read_bits(32)?;
            vps_poc_proportional_to_timing_flag = r.read_bit()?;
            if vps_poc_proportional_to_timing_flag {
                let ticks = r.read_ue()?;
                if ticks == u32::MAX {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "vps_num_ticks_poc_diff_one_minus1",
                        value: i64::from(ticks),
                        min: 0,
                        max: i64::from(u32::MAX - 1),
                    });
                }
                vps_num_ticks_poc_diff_one_minus1 = ticks;
            }

            let vps_num_hrd_parameters = r.read_ue()?;
            let max_hrd_params = vps_num_layer_sets_minus1 + 1;
            if vps_num_hrd_parameters > max_hrd_params {
                return Err(ParserErrorH265::OutOfRange {
                    field: "vps_num_hrd_parameters",
                    value: i64::from(vps_num_hrd_parameters),
                    min: 0,
                    max: i64::from(max_hrd_params),
                });
            }

            let mut prev_hrd_flags = None;
            for i in 0..vps_num_hrd_parameters {
                let hrd_layer_set_idx = r.read_ue()?;
                if hrd_layer_set_idx > vps_num_layer_sets_minus1 {
                    return Err(ParserErrorH265::OutOfRange {
                        field: "hrd_layer_set_idx",
                        value: i64::from(hrd_layer_set_idx),
                        min: 0,
                        max: i64::from(vps_num_layer_sets_minus1),
                    });
                }
                let cprms_present_flag = if i > 0 { r.read_bit()? } else { true };
                prev_hrd_flags = Some(skip_hrd_parameters(
                    &mut r,
                    cprms_present_flag,
                    vps_max_sub_layers_minus1,
                    prev_hrd_flags,
                )?);
            }
        }

        let vps_extension_flag = r.read_bit()?;
        if !vps_extension_flag {
            r.read_rbsp_trailing_bits()?;
        }

        Ok(Self {
            vps_video_parameter_set_id,
            vps_base_layer_internal_flag,
            vps_base_layer_available_flag,
            vps_max_layers_minus1,
            vps_max_sub_layers_minus1,
            vps_temporal_id_nesting_flag,
            profile_tier_level,
            sub_layer_ordering_info,
            vps_max_layer_id,
            vps_num_layer_sets_minus1: vps_num_layer_sets_minus1 as u16,
            vps_timing_info_present_flag,
            vps_num_units_in_tick,
            vps_time_scale,
            vps_poc_proportional_to_timing_flag,
            vps_num_ticks_poc_diff_one_minus1,
            vps_extension_flag,
        })
    }
}
