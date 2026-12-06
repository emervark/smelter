use std::{collections::hash_map::Entry, sync::Arc};

use ash::vk;
use h264_reader::nal::{
    pps::PicParameterSet,
    sps::{Profile, SeqParameterSet},
};
use rustc_hash::FxHashMap;

use crate::{
    PixelFormat,
    backends::vulkan::{
        VulkanDecoderError,
        codec::{
            DecodeCodec, DecodePictureMeta, ParameterSetUpdate,
            h264::{
                H264Codec, H264VkParameters,
                parameters::{
                    H264DecodeProfileInfo, SeqParameterSetExt as _, VkH264PictureParameterSet,
                    VkH264SequenceParameterSet, h264_level_idc_to_max_dpb_mbs,
                    vk_to_h264_level_idc,
                },
            },
        },
        vulkan_decoder::SessionParams,
        vulkan_device::caps::NativeDecodeProfileCapabilities,
        wrappers::ProfileInfo,
    },
    device::{ColorRange, ColorSpace},
    frame_sorter::{DecodeResultMetadata, FrameFlushBehavior},
    parser::reference_manager::{DecodeInformation, ReferenceId},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H264DecodeProfileKey {
    pub(crate) profile_idc: vk::native::StdVideoH264ProfileIdc,
    pub(crate) picture_layout: vk::VideoDecodeH264PictureLayoutFlagsKHR,
}

pub(crate) enum H264ParameterSet {
    Sps(SeqParameterSet),
    Pps(PicParameterSet),
}

#[derive(Default)]
pub(crate) struct H264ParameterSetStore {
    sps: FxHashMap<u8, (SeqParameterSet, VkH264SequenceParameterSet)>,
    pps: FxHashMap<(u8, u8), VkH264PictureParameterSet>,
}

pub(crate) struct H264PictureInfoData {
    std_picture_info: vk::native::StdVideoDecodeH264PictureInfo,
    slice_offsets: Vec<u32>,
}

fn calculate_max_num_reorder_frames(sps: &SeqParameterSet) -> Result<u64, VulkanDecoderError> {
    let fallback_max_num_reorder_frames = if [44u8, 86, 100, 110, 122, 244]
        .contains(&sps.profile_idc.into())
        && sps.constraint_flags.flag3()
    {
        0
    } else if let Profile::Baseline = sps.profile() {
        0
    } else {
        h264_level_idc_to_max_dpb_mbs(sps.level_idc)?
            / ((sps.pic_width_in_mbs_minus1 as u64 + 1)
                * (sps.pic_height_in_map_units_minus1 as u64 + 1))
    };

    let max_num_reorder_frames = sps
        .vui_parameters
        .as_ref()
        .and_then(|v| v.bitstream_restrictions.as_ref())
        .map(|b| b.max_num_reorder_frames as u64)
        .unwrap_or(fallback_max_num_reorder_frames)
        .min(16);

    Ok(max_num_reorder_frames)
}

fn session_params_from_sps<'a>(
    sps: &SeqParameterSet,
    usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
) -> Result<SessionParams<'a, H264Codec>, VulkanDecoderError> {
    let decode_profile = H264DecodeProfileInfo::from_sps_decode(sps, usage_info)?;
    Ok(SessionParams {
        max_coded_extent: sps.coded_size(),
        max_dpb_slots: sps.max_num_ref_frames + 1,
        max_active_references: sps.max_num_ref_frames,
        max_num_reorder_frames: calculate_max_num_reorder_frames(sps)?,
        profile_info: Arc::new(decode_profile.profile_info),
        profile_key: H264DecodeProfileKey {
            profile_idc: decode_profile.profile_idc,
            picture_layout: decode_profile.picture_layout,
        },
        level_idc: sps.level_idc,
    })
}

impl DecodeCodec for H264Codec {
    type DecodeProfileKey = H264DecodeProfileKey;
    type ParameterSetStore = H264ParameterSetStore;
    type ParameterSet = H264ParameterSet;
    type DecodeInfo = DecodeInformation;

    type StdReferenceInfo = vk::native::StdVideoDecodeH264ReferenceInfo;
    type DpbSlotInfo<'a> = vk::VideoDecodeH264DpbSlotInfoKHR<'a>;

    type PictureInfoData = H264PictureInfoData;
    type PictureInfo<'a> = vk::VideoDecodeH264PictureInfoKHR<'a>;

    fn has_any_decode_profile(caps: &Self::NativeDecodeCodecCapabilities) -> bool {
        caps.max_profile().is_some()
    }

    fn decode_profile_capabilities<'a>(
        caps: &'a Self::NativeDecodeCodecCapabilities,
        profile_key: &Self::DecodeProfileKey,
    ) -> Option<&'a NativeDecodeProfileCapabilities<Self>> {
        match profile_key.profile_idc {
            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE => caps
                .baseline
                .as_ref()
                .or_else(|| caps.profile(caps.max_profile()?)),
            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN => {
                caps.main.as_ref().or(caps.high.as_ref())
            }
            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH => {
                caps.high.as_ref()
            }
            _ => None,
        }
    }

    fn max_level_idc(
        caps: &Self::CodecSpecificDecodeCapabilities<'_>,
    ) -> Result<u8, VulkanDecoderError> {
        vk_to_h264_level_idc(caps.max_level_idc)
    }

    fn is_profile_compatible(
        current: &Self::DecodeProfileKey,
        new: &Self::DecodeProfileKey,
    ) -> bool {
        current.profile_idc >= new.profile_idc && current.picture_layout == new.picture_layout
    }

    fn can_share_session(current: &Self::DecodeProfileKey, new: &Self::DecodeProfileKey) -> bool {
        current.picture_layout == new.picture_layout
    }

    fn combine_profile<'a>(
        current_key: Self::DecodeProfileKey,
        current_info: Arc<ProfileInfo<'a>>,
        new_key: Self::DecodeProfileKey,
        new_info: Arc<ProfileInfo<'a>>,
    ) -> (Self::DecodeProfileKey, Arc<ProfileInfo<'a>>) {
        if current_key.profile_idc >= new_key.profile_idc {
            (current_key, current_info)
        } else {
            (new_key, new_info)
        }
    }

    fn requires_existing_session(param: &Self::ParameterSet) -> bool {
        matches!(param, H264ParameterSet::Pps(_))
    }

    fn session_params_from_parameter_set<'a>(
        param: &Self::ParameterSet,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<Option<SessionParams<'a, Self>>, VulkanDecoderError> {
        let H264ParameterSet::Sps(sps) = param else {
            return Ok(None);
        };

        session_params_from_sps(sps, usage_info).map(Some)
    }

    fn session_params_for_picture<'a>(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<SessionParams<'a, Self>, VulkanDecoderError> {
        let (sps, _) =
            store
                .sps
                .get(&decode_info.sps_id)
                .ok_or(VulkanDecoderError::InvalidInputData(format!(
                    "Unknown SPS id {}",
                    decode_info.sps_id
                )))?;

        session_params_from_sps(sps, usage_info)
    }

    fn insert_parameter_set<'a>(
        store: &'a mut Self::ParameterSetStore,
        param: Self::ParameterSet,
    ) -> Result<ParameterSetUpdate<'a, Self>, VulkanDecoderError> {
        match param {
            H264ParameterSet::Sps(sps) => {
                let key = sps.seq_parameter_set_id.id();
                let vk_sps = VkH264SequenceParameterSet::from(&sps);
                match store.sps.entry(key) {
                    Entry::Occupied(mut e) => {
                        let std_sps = vk_sps.sps;
                        e.insert((sps, vk_sps));
                        Ok(ParameterSetUpdate::Replace(H264VkParameters {
                            sps: vec![std_sps],
                            pps: Vec::new(),
                        }))
                    }
                    Entry::Vacant(e) => {
                        let std_sps = vk_sps.sps;
                        e.insert((sps, vk_sps));
                        Ok(ParameterSetUpdate::Add(H264VkParameters {
                            sps: vec![std_sps],
                            pps: Vec::new(),
                        }))
                    }
                }
            }
            H264ParameterSet::Pps(pps) => {
                let key = (pps.seq_parameter_set_id.id(), pps.pic_parameter_set_id.id());
                let vk_pps = VkH264PictureParameterSet::from(&pps);
                match store.pps.entry(key) {
                    Entry::Occupied(mut e) => {
                        let std_pps = vk_pps.pps;
                        e.insert(vk_pps);
                        Ok(ParameterSetUpdate::Replace(H264VkParameters {
                            sps: Vec::new(),
                            pps: vec![std_pps],
                        }))
                    }
                    Entry::Vacant(e) => {
                        let std_pps = vk_pps.pps;
                        e.insert(vk_pps);
                        Ok(ParameterSetUpdate::Add(H264VkParameters {
                            sps: Vec::new(),
                            pps: vec![std_pps],
                        }))
                    }
                }
            }
        }
    }

    fn all_vk_parameters<'a>(
        store: &'a Self::ParameterSetStore,
        _profile_key: &Self::DecodeProfileKey,
    ) -> Self::VkParameters<'a> {
        H264VkParameters {
            sps: store.sps.values().map(|(_, vk_sps)| vk_sps.sps).collect(),
            pps: store.pps.values().map(|vk_pps| vk_pps.pps).collect(),
        }
    }

    fn active_picture_meta(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
    ) -> Result<DecodePictureMeta, VulkanDecoderError> {
        let (sps, _) =
            store
                .sps
                .get(&decode_info.sps_id)
                .ok_or(VulkanDecoderError::InvalidInputData(format!(
                    "Unknown SPS id {}",
                    decode_info.sps_id
                )))?;

        Ok(DecodePictureMeta {
            coded_extent: sps.coded_size(),
            cropped_extent: sps.size()?,
            crop_offset: vk::Offset2D { x: 0, y: 0 },
            color_space: ColorSpace::from(sps),
            color_range: ColorRange::from(sps),
            pixel_format: PixelFormat::Nv12,
        })
    }

    fn bitstream_bytes(decode_info: &Self::DecodeInfo) -> &[u8] {
        &decode_info.rbsp_bytes
    }

    fn retains_reference_slot(_decode_info: &Self::DecodeInfo) -> bool {
        true
    }

    fn setup_reference_info(decode_info: &Self::DecodeInfo) -> Self::StdReferenceInfo {
        decode_info.picture_info.into()
    }

    fn dpb_slot_info<'a>(ref_info: &'a Self::StdReferenceInfo) -> Self::DpbSlotInfo<'a> {
        vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(ref_info)
    }

    fn reference_pictures(
        decode_info: &Self::DecodeInfo,
    ) -> Vec<(ReferenceId, Self::StdReferenceInfo)> {
        decode_info
            .reference_pictures
            .iter()
            .map(|&ref_info| (ref_info.id, ref_info.into()))
            .collect()
    }

    fn picture_info_data(
        decode_info: &Self::DecodeInfo,
        is_reset: bool,
        _reference_id_to_dpb_slot: &FxHashMap<ReferenceId, usize>,
    ) -> Result<Self::PictureInfoData, VulkanDecoderError> {
        let is_idr = is_reset;
        let is_reference = true;

        let std_picture_info = vk::native::StdVideoDecodeH264PictureInfo {
            flags: vk::native::StdVideoDecodeH264PictureInfoFlags {
                _bitfield_align_1: [],
                __bindgen_padding_0: [0; 3],
                _bitfield_1: vk::native::StdVideoDecodeH264PictureInfoFlags::new_bitfield_1(
                    matches!(
                        decode_info.header.field_pic,
                        h264_reader::nal::slice::FieldPic::Field(..)
                    )
                    .into(),
                    is_idr.into(),
                    is_idr.into(),
                    0,
                    is_reference.into(),
                    0,
                ),
            },
            PicOrderCnt: decode_info.picture_info.PicOrderCnt_for_decoding,
            seq_parameter_set_id: decode_info.sps_id,
            pic_parameter_set_id: decode_info.pps_id,
            frame_num: decode_info.header.frame_num,
            idr_pic_id: decode_info.header.idr_pic_id.map(|a| a as u16).unwrap_or(0),
            reserved1: 0,
            reserved2: 0,
        };

        let slice_offsets = decode_info
            .slice_indices
            .iter()
            .map(|&x| x as u32)
            .collect();

        Ok(H264PictureInfoData {
            std_picture_info,
            slice_offsets,
        })
    }

    fn picture_info<'a>(data: &'a Self::PictureInfoData) -> Self::PictureInfo<'a> {
        vk::VideoDecodeH264PictureInfoKHR::default()
            .std_picture_info(&data.std_picture_info)
            .slice_offsets(&data.slice_offsets)
    }

    fn decode_result_metadata(
        decode_info: &Self::DecodeInfo,
        is_reset: bool,
        picture_meta: &DecodePictureMeta,
    ) -> DecodeResultMetadata {
        DecodeResultMetadata {
            pic_order_cnt: decode_info.picture_info.PicOrderCnt_for_decoding[0],
            max_num_reorder_frames: decode_info.max_num_reorder_frames,
            flush_behavior: if is_reset {
                FrameFlushBehavior::FlushAndEmitImmediately
            } else {
                FrameFlushBehavior::None
            },
            pts: decode_info.pts,
            color_space: picture_meta.color_space,
            color_range: picture_meta.color_range,
            pixel_format: picture_meta.pixel_format,
            cropped_width: picture_meta.cropped_extent.width,
            cropped_height: picture_meta.cropped_extent.height,
            crop_offset_x: picture_meta.crop_offset.x as u32,
            crop_offset_y: picture_meta.crop_offset.y as u32,
            output_frame: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::vulkan::vulkan_device::caps::NativeDecodeH264Capabilities;

    fn dummy_caps() -> NativeDecodeProfileCapabilities<H264Codec> {
        NativeDecodeProfileCapabilities {
            video_capabilities: vk::VideoCapabilitiesKHR::default(),
            decode_capabilities: vk::VideoDecodeCapabilitiesKHR::default(),
            codec_decode_capabilities: vk::VideoDecodeH264CapabilitiesKHR::default(),
            dpb_format_properties: vk::VideoFormatPropertiesKHR::default(),
            dst_format_properties: None,
        }
    }

    fn key(profile_idc: vk::native::StdVideoH264ProfileIdc) -> H264DecodeProfileKey {
        H264DecodeProfileKey {
            profile_idc,
            picture_layout: vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE,
        }
    }

    #[test]
    fn main_profile_does_not_fall_back_to_baseline() {
        let baseline_only = NativeDecodeH264Capabilities {
            baseline: Some(dummy_caps()),
            main: None,
            high: None,
        };
        assert!(
            H264Codec::decode_profile_capabilities(
                &baseline_only,
                &key(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE),
            )
            .is_some()
        );
        assert!(
            H264Codec::decode_profile_capabilities(
                &baseline_only,
                &key(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN),
            )
            .is_none()
        );
        assert!(
            H264Codec::decode_profile_capabilities(
                &baseline_only,
                &key(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH),
            )
            .is_none()
        );

        let high_only = NativeDecodeH264Capabilities {
            baseline: None,
            main: None,
            high: Some(dummy_caps()),
        };
        assert!(
            H264Codec::decode_profile_capabilities(
                &high_only,
                &key(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN),
            )
            .is_some()
        );
    }
}
