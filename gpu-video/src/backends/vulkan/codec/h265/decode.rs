use std::{collections::hash_map::Entry, sync::Arc};

use ash::vk;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    PixelFormat,
    backends::vulkan::{
        VulkanDecoderError,
        codec::{
            DecodeCodec, DecodePictureMeta, ParameterSetUpdate,
            h265::{
                H265Codec, H265VkParameters,
                parameters::{
                    VkH265PictureParameterSet, VkH265SequenceParameterSet, VkH265VideoParameterSet,
                    h265_decode_profile_idc, h265_decode_profile_info, vk_to_h265_level_idc,
                },
            },
        },
        vulkan_decoder::SessionParams,
        vulkan_device::caps::NativeDecodeProfileCapabilities,
        wrappers::ProfileInfo,
    },
    device::{ColorRange, ColorSpace},
    frame_sorter::{DecodeResultMetadata, FrameFlushBehavior},
    parser::{
        h265::{
            pps::Pps,
            reference_manager::{DecodeInformationH265, MAX_REF_PIC_SET_LIST_SIZE},
            sps::Sps,
            vps::Vps,
        },
        reference_manager::ReferenceId,
    },
};

/// Unused DPB slot sentinel (`STD_VIDEO_H265_NO_REFERENCE_PICTURE = 0xFF`).
const NO_REFERENCE_PICTURE: u8 = 0xFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H265DecodeProfileKey {
    pub(crate) profile_idc: vk::native::StdVideoH265ProfileIdc,
}

pub(crate) enum H265ParameterSet {
    Vps(Arc<Vps>),
    Sps(Arc<Sps>),
    Pps(Arc<Pps>),
}

#[derive(Default)]
pub(crate) struct H265ParameterSetStore {
    vps: FxHashMap<u8, (Arc<Vps>, VkH265VideoParameterSet)>,
    sps: FxHashMap<(u8, u8), (Arc<Sps>, VkH265SequenceParameterSet)>,
    sps_by_id: FxHashMap<u8, Arc<Sps>>,
    pps: FxHashMap<(u8, u8, u8), (Arc<Pps>, VkH265PictureParameterSet)>,
}

pub(crate) struct H265PictureInfoData {
    pub(crate) std_picture_info: vk::native::StdVideoDecodeH265PictureInfo,
    pub(crate) slice_segment_offsets: Vec<u32>,
}

fn fill_ref_pic_set_slots(
    entries: &[Option<ReferenceId>],
    reference_id_to_dpb_slot: &FxHashMap<ReferenceId, usize>,
) -> Result<[u8; MAX_REF_PIC_SET_LIST_SIZE], VulkanDecoderError> {
    if entries.len() > MAX_REF_PIC_SET_LIST_SIZE {
        return Err(VulkanDecoderError::InvalidInputData(format!(
            "H.265 reference picture set list length {} exceeds {MAX_REF_PIC_SET_LIST_SIZE}",
            entries.len()
        )));
    }

    let mut slots = [NO_REFERENCE_PICTURE; MAX_REF_PIC_SET_LIST_SIZE];
    for (dst, maybe_ref_id) in slots.iter_mut().zip(entries.iter()) {
        if let Some(ref_id) = maybe_ref_id {
            let slot_idx = *reference_id_to_dpb_slot
                .get(ref_id)
                .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;
            *dst = u8::try_from(slot_idx).map_err(|_| {
                VulkanDecoderError::InvalidInputData(format!(
                    "DPB slot index {slot_idx} exceeds u8::MAX"
                ))
            })?;
        }
    }

    Ok(slots)
}

fn make_std_reference_info(
    pic_order_cnt_val: i32,
    used_for_long_term_reference: bool,
    unused_for_reference: bool,
) -> vk::native::StdVideoDecodeH265ReferenceInfo {
    let mut flags: vk::native::StdVideoDecodeH265ReferenceInfoFlags = unsafe { std::mem::zeroed() };
    flags.set_used_for_long_term_reference(used_for_long_term_reference as u32);
    flags.set_unused_for_reference(unused_for_reference as u32);

    vk::native::StdVideoDecodeH265ReferenceInfo {
        flags,
        PicOrderCntVal: pic_order_cnt_val,
    }
}

fn session_params_from_sps<'a>(
    sps: &Sps,
    usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
) -> Result<SessionParams<'a, H265Codec>, VulkanDecoderError> {
    let (profile_info, profile_idc) = h265_decode_profile_info(sps, usage_info)?;
    let max_active_references = sps.max_dec_pic_buffering_minus1_max() as u32;
    let max_dpb_slots = max_active_references + 1;
    let max_sub_layer = usize::from(sps.sps_max_sub_layers_minus1);
    let max_num_reorder_frames =
        u64::from(sps.sub_layer_ordering_info.max_num_reorder_pics[max_sub_layer]);

    Ok(SessionParams {
        max_coded_extent: vk::Extent2D {
            width: sps.pic_width_in_luma_samples,
            height: sps.pic_height_in_luma_samples,
        },
        max_dpb_slots,
        max_active_references,
        max_num_reorder_frames,
        profile_info: Arc::new(profile_info),
        profile_key: H265DecodeProfileKey { profile_idc },
        level_idc: sps.profile_tier_level.general_level_idc,
    })
}

fn active_sps<'a>(
    store: &'a H265ParameterSetStore,
    decode_info: &DecodeInformationH265,
) -> Result<&'a Sps, VulkanDecoderError> {
    store
        .sps
        .get(&(decode_info.vps_id, decode_info.sps_id))
        .map(|(sps, _)| sps.as_ref())
        .or_else(|| store.sps_by_id.get(&decode_info.sps_id).map(Arc::as_ref))
        .ok_or_else(|| {
            VulkanDecoderError::InvalidInputData(format!(
                "Unknown H.265 SPS id {} (VPS id {})",
                decode_info.sps_id, decode_info.vps_id
            ))
        })
}

impl DecodeCodec for H265Codec {
    type DecodeProfileKey = H265DecodeProfileKey;
    type ParameterSetStore = H265ParameterSetStore;
    type ParameterSet = H265ParameterSet;
    type DecodeInfo = Box<DecodeInformationH265>;

    type StdReferenceInfo = vk::native::StdVideoDecodeH265ReferenceInfo;
    type DpbSlotInfo<'a> = vk::VideoDecodeH265DpbSlotInfoKHR<'a>;

    type PictureInfoData = H265PictureInfoData;
    type PictureInfo<'a> = vk::VideoDecodeH265PictureInfoKHR<'a>;

    fn has_any_decode_profile(caps: &Self::NativeDecodeCodecCapabilities) -> bool {
        caps.has_any_profile()
    }

    fn decode_profile_capabilities<'a>(
        caps: &'a Self::NativeDecodeCodecCapabilities,
        profile_key: &Self::DecodeProfileKey,
    ) -> Option<&'a NativeDecodeProfileCapabilities<Self>> {
        caps.profile_for_idc(profile_key.profile_idc)
    }

    fn max_level_idc(
        caps: &Self::CodecSpecificDecodeCapabilities<'_>,
    ) -> Result<u8, VulkanDecoderError> {
        vk_to_h265_level_idc(caps.max_level_idc)
    }

    fn is_profile_compatible(
        current: &Self::DecodeProfileKey,
        new: &Self::DecodeProfileKey,
    ) -> bool {
        current.profile_idc == new.profile_idc
    }

    fn can_share_session(current: &Self::DecodeProfileKey, new: &Self::DecodeProfileKey) -> bool {
        current.profile_idc == new.profile_idc
    }

    fn combine_profile<'a>(
        _current_key: Self::DecodeProfileKey,
        _current_info: Arc<ProfileInfo<'a>>,
        new_key: Self::DecodeProfileKey,
        new_info: Arc<ProfileInfo<'a>>,
    ) -> (Self::DecodeProfileKey, Arc<ProfileInfo<'a>>) {
        (new_key, new_info)
    }

    fn requires_existing_session(param: &Self::ParameterSet) -> bool {
        matches!(param, H265ParameterSet::Pps(_))
    }

    fn session_params_from_parameter_set<'a>(
        param: &Self::ParameterSet,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<Option<SessionParams<'a, Self>>, VulkanDecoderError> {
        let H265ParameterSet::Sps(sps) = param else {
            return Ok(None);
        };

        session_params_from_sps(sps, usage_info).map(Some)
    }

    fn session_params_for_picture<'a>(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<SessionParams<'a, Self>, VulkanDecoderError> {
        let sps = active_sps(store, decode_info)?;
        session_params_from_sps(sps, usage_info)
    }

    fn insert_parameter_set<'a>(
        store: &'a mut Self::ParameterSetStore,
        param: Self::ParameterSet,
    ) -> Result<ParameterSetUpdate<'a, Self>, VulkanDecoderError> {
        match param {
            H265ParameterSet::Vps(vps) => {
                let key = vps.vps_video_parameter_set_id;
                match store.vps.entry(key) {
                    Entry::Occupied(mut e) => {
                        if e.get().0.as_ref() == vps.as_ref() {
                            return Ok(ParameterSetUpdate::Unchanged);
                        }
                        let vk_vps = VkH265VideoParameterSet::from_parsed(&vps);
                        let std_vps = vk_vps.vps;
                        e.insert((vps, vk_vps));
                        Ok(ParameterSetUpdate::Replace(H265VkParameters {
                            vps: vec![std_vps],
                            sps: Vec::new(),
                            pps: Vec::new(),
                        }))
                    }
                    Entry::Vacant(e) => {
                        let vk_vps = VkH265VideoParameterSet::from_parsed(&vps);
                        let std_vps = vk_vps.vps;
                        e.insert((vps, vk_vps));
                        Ok(ParameterSetUpdate::Add(H265VkParameters {
                            vps: vec![std_vps],
                            sps: Vec::new(),
                            pps: Vec::new(),
                        }))
                    }
                }
            }
            H265ParameterSet::Sps(sps) => {
                store
                    .sps_by_id
                    .insert(sps.sps_seq_parameter_set_id, Arc::clone(&sps));
                let key = (sps.sps_video_parameter_set_id, sps.sps_seq_parameter_set_id);
                match store.sps.entry(key) {
                    Entry::Occupied(mut e) => {
                        if e.get().0.as_ref() == sps.as_ref() {
                            return Ok(ParameterSetUpdate::Unchanged);
                        }
                        let vk_sps = VkH265SequenceParameterSet::from_parsed(&sps);
                        let std_sps = vk_sps.sps;
                        e.insert((sps, vk_sps));
                        Ok(ParameterSetUpdate::Replace(H265VkParameters {
                            vps: Vec::new(),
                            sps: vec![std_sps],
                            pps: Vec::new(),
                        }))
                    }
                    Entry::Vacant(e) => {
                        let vk_sps = VkH265SequenceParameterSet::from_parsed(&sps);
                        let std_sps = vk_sps.sps;
                        e.insert((sps, vk_sps));
                        Ok(ParameterSetUpdate::Add(H265VkParameters {
                            vps: Vec::new(),
                            sps: vec![std_sps],
                            pps: Vec::new(),
                        }))
                    }
                }
            }
            H265ParameterSet::Pps(pps) => {
                let sps = store
                    .sps_by_id
                    .get(&pps.pps_seq_parameter_set_id)
                    .ok_or_else(|| {
                        VulkanDecoderError::InvalidInputData(format!(
                            "PPS {} references unknown SPS {}",
                            pps.pps_pic_parameter_set_id, pps.pps_seq_parameter_set_id
                        ))
                    })?;
                let vps_id = sps.sps_video_parameter_set_id;
                let key = (
                    vps_id,
                    pps.pps_seq_parameter_set_id,
                    pps.pps_pic_parameter_set_id,
                );

                match store.pps.entry(key) {
                    Entry::Occupied(mut e) => {
                        if e.get().0.as_ref() == pps.as_ref() {
                            return Ok(ParameterSetUpdate::Unchanged);
                        }
                        let vk_pps = VkH265PictureParameterSet::from_parsed(&pps, vps_id);
                        let std_pps = vk_pps.pps;
                        e.insert((pps, vk_pps));
                        Ok(ParameterSetUpdate::Replace(H265VkParameters {
                            vps: Vec::new(),
                            sps: Vec::new(),
                            pps: vec![std_pps],
                        }))
                    }
                    Entry::Vacant(e) => {
                        let vk_pps = VkH265PictureParameterSet::from_parsed(&pps, vps_id);
                        let std_pps = vk_pps.pps;
                        e.insert((pps, vk_pps));
                        Ok(ParameterSetUpdate::Add(H265VkParameters {
                            vps: Vec::new(),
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
        profile_key: &Self::DecodeProfileKey,
    ) -> Self::VkParameters<'a> {
        let mut matching_sps_keys = FxHashSet::default();
        let sps = store
            .sps
            .iter()
            .filter_map(|(&key, (sps, vk_sps))| {
                let matches = h265_decode_profile_idc(sps)
                    .ok()
                    .is_some_and(|(idc, _)| idc == profile_key.profile_idc);
                if matches {
                    matching_sps_keys.insert(key);
                    Some(vk_sps.sps)
                } else {
                    None
                }
            })
            .collect();
        let pps = store
            .pps
            .iter()
            .filter_map(|(&(vps_id, sps_id, _), (_, vk_pps))| {
                matching_sps_keys
                    .contains(&(vps_id, sps_id))
                    .then_some(vk_pps.pps)
            })
            .collect();

        H265VkParameters {
            vps: store.vps.values().map(|(_, vk_vps)| vk_vps.vps).collect(),
            sps,
            pps,
        }
    }

    fn active_picture_meta(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
    ) -> Result<DecodePictureMeta, VulkanDecoderError> {
        let sps = active_sps(store, decode_info)?;
        let (profile_idc, _) = h265_decode_profile_idc(sps)?;
        let pixel_format = match profile_idc {
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN => PixelFormat::Nv12,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10 => {
                PixelFormat::P010
            }
            _ => {
                return Err(VulkanDecoderError::UnsupportedProfile(format!(
                    "unsupported H.265 decode profile_idc {profile_idc}"
                )));
            }
        };

        let (cropped_width, cropped_height) = sps.cropped_dimensions();
        // Main / Main10 4:2:0 enforce chroma_format_idc == 1 and separate_colour_plane_flag == false,
        // so SubWidthC = 2 and SubHeightC = 2.
        let crop_offset = match sps.conformance_window {
            Some(win) => vk::Offset2D {
                x: i32::try_from(win.left_offset.saturating_mul(2)).map_err(|_| {
                    VulkanDecoderError::InvalidInputData("crop_offset_x overflows i32".into())
                })?,
                y: i32::try_from(win.top_offset.saturating_mul(2)).map_err(|_| {
                    VulkanDecoderError::InvalidInputData("crop_offset_y overflows i32".into())
                })?,
            },
            None => vk::Offset2D { x: 0, y: 0 },
        };

        Ok(DecodePictureMeta {
            coded_extent: vk::Extent2D {
                width: sps.pic_width_in_luma_samples,
                height: sps.pic_height_in_luma_samples,
            },
            cropped_extent: vk::Extent2D {
                width: cropped_width,
                height: cropped_height,
            },
            crop_offset,
            color_space: ColorSpace::from(sps),
            color_range: ColorRange::from(sps),
            pixel_format,
        })
    }

    fn bitstream_bytes(decode_info: &Self::DecodeInfo) -> &[u8] {
        &decode_info.bitstream
    }

    fn retains_reference_slot(decode_info: &Self::DecodeInfo) -> bool {
        decode_info.is_reference
    }

    fn setup_reference_info(decode_info: &Self::DecodeInfo) -> Self::StdReferenceInfo {
        make_std_reference_info(
            decode_info.pic_order_cnt_val,
            false,
            !decode_info.is_reference,
        )
    }

    fn dpb_slot_info<'a>(ref_info: &'a Self::StdReferenceInfo) -> Self::DpbSlotInfo<'a> {
        vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(ref_info)
    }

    fn reference_pictures(
        decode_info: &Self::DecodeInfo,
    ) -> Vec<(ReferenceId, Self::StdReferenceInfo)> {
        decode_info
            .reference_pictures
            .iter()
            .map(|r| {
                (
                    r.id,
                    make_std_reference_info(
                        r.pic_order_cnt_val,
                        r.used_for_long_term_reference,
                        false,
                    ),
                )
            })
            .collect()
    }

    fn picture_info_data(
        decode_info: &Self::DecodeInfo,
        _is_reset: bool,
        reference_id_to_dpb_slot: &FxHashMap<ReferenceId, usize>,
    ) -> Result<Self::PictureInfoData, VulkanDecoderError> {
        let mut flags: vk::native::StdVideoDecodeH265PictureInfoFlags =
            unsafe { std::mem::zeroed() };
        flags.set_IrapPicFlag(decode_info.is_irap as u32);
        flags.set_IdrPicFlag(decode_info.is_idr as u32);
        flags.set_IsReference(decode_info.is_reference as u32);
        flags.set_short_term_ref_pic_set_sps_flag(
            decode_info.short_term_ref_pic_set_sps_flag as u32,
        );

        let ref_pic_set_st_curr_before = fill_ref_pic_set_slots(
            &decode_info.ref_pic_set_st_curr_before,
            reference_id_to_dpb_slot,
        )?;
        let ref_pic_set_st_curr_after = fill_ref_pic_set_slots(
            &decode_info.ref_pic_set_st_curr_after,
            reference_id_to_dpb_slot,
        )?;
        let ref_pic_set_lt_curr =
            fill_ref_pic_set_slots(&decode_info.ref_pic_set_lt_curr, reference_id_to_dpb_slot)?;

        let std_picture_info = vk::native::StdVideoDecodeH265PictureInfo {
            flags,
            sps_video_parameter_set_id: decode_info.vps_id,
            pps_seq_parameter_set_id: decode_info.sps_id,
            pps_pic_parameter_set_id: decode_info.pps_id,
            NumDeltaPocsOfRefRpsIdx: decode_info.num_delta_pocs_of_ref_rps_idx,
            PicOrderCntVal: decode_info.pic_order_cnt_val,
            NumBitsForSTRefPicSetInSlice: decode_info.num_bits_for_st_ref_pic_set_in_slice,
            reserved: 0,
            RefPicSetStCurrBefore: ref_pic_set_st_curr_before,
            RefPicSetStCurrAfter: ref_pic_set_st_curr_after,
            RefPicSetLtCurr: ref_pic_set_lt_curr,
        };

        Ok(H265PictureInfoData {
            std_picture_info,
            slice_segment_offsets: decode_info.slice_segment_offsets.clone(),
        })
    }

    fn picture_info<'a>(data: &'a Self::PictureInfoData) -> Self::PictureInfo<'a> {
        vk::VideoDecodeH265PictureInfoKHR::default()
            .std_picture_info(&data.std_picture_info)
            .slice_segment_offsets(&data.slice_segment_offsets)
    }

    fn decode_result_metadata(
        decode_info: &Self::DecodeInfo,
        _is_reset: bool,
        picture_meta: &DecodePictureMeta,
    ) -> DecodeResultMetadata {
        let flush_behavior = if decode_info.no_output_of_prior_pics {
            match decode_info.flush_behavior {
                FrameFlushBehavior::FlushAndEmitImmediately => {
                    FrameFlushBehavior::DiscardAndEmitImmediately
                }
                FrameFlushBehavior::FlushBeforePush => FrameFlushBehavior::DiscardBeforePush,
                other => other,
            }
        } else {
            decode_info.flush_behavior
        };

        DecodeResultMetadata {
            pic_order_cnt: decode_info.pic_order_cnt_val,
            max_num_reorder_frames: decode_info.max_num_reorder_frames,
            flush_behavior,
            pts: decode_info.pts,
            color_space: picture_meta.color_space,
            color_range: picture_meta.color_range,
            pixel_format: picture_meta.pixel_format,
            cropped_width: picture_meta.cropped_extent.width,
            cropped_height: picture_meta.cropped_extent.height,
            crop_offset_x: picture_meta.crop_offset.x as u32,
            crop_offset_y: picture_meta.crop_offset.y as u32,
            output_frame: decode_info.pic_output_flag,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        device::CorruptedStateHandling,
        frame_sorter::{DecodeResult, FrameSorter},
        parser::{
            h265::{
                HvccPrefixLength, InputBytestreamFormatH265, ParserH265, ParserOptionsH265,
                common::{ScalingLists, ShortTermRefPicSet},
                pps::TileParams,
                reference_manager::{
                    DecoderInstructionH265, ReferenceContextH265,
                    compile_to_decoder_instructions_h265,
                },
                sps::{ConformanceWindow, LongTermRefPicSps},
            },
            reference_manager::ReferenceManagementError,
        },
    };

    const MAIN8_OPENGOP: &[u8] =
        include_bytes!("../../../../parser/h265/test_data/main8_bframes_opengop.hevc");
    const MAIN8_NVENC: &[u8] =
        include_bytes!("../../../../parser/h265/test_data/main8_nvenc.hevc");
    const MAIN10: &[u8] = include_bytes!("../../../../parser/h265/test_data/main10.hevc");

    struct SimulatedDecodedPicture {
        reset_session: bool,
        pixel_format: PixelFormat,
        std_picture_info: vk::native::StdVideoDecodeH265PictureInfo,
        setup_reference_info: vk::native::StdVideoDecodeH265ReferenceInfo,
        references: Vec<(ReferenceId, vk::native::StdVideoDecodeH265ReferenceInfo)>,
        slice_segment_offsets: Vec<u32>,
    }

    struct SimulatedDpb {
        store: H265ParameterSetStore,
        slot_active_bitmap: u32,
        max_dpb_slots: u32,
        max_active_references: u32,
        reference_id_to_dpb_slot: FxHashMap<ReferenceId, usize>,
        last_non_reference_id: Option<ReferenceId>,
        peak_active_slots: u32,
        peak_active_references: usize,
        frame_sorter: FrameSorter<i32>,
        emitted_pocs: Vec<i32>,
        emitted_bit_depths: Vec<u8>,
        decoded_pictures: Vec<SimulatedDecodedPicture>,
        param_updates: Vec<&'static str>,
        active_session_params: Option<SessionParams<'static, H265Codec>>,
        session_recreations: usize,
    }

    impl SimulatedDpb {
        fn new() -> Self {
            Self {
                store: H265ParameterSetStore::default(),
                slot_active_bitmap: 0,
                max_dpb_slots: 0,
                max_active_references: 0,
                reference_id_to_dpb_slot: FxHashMap::default(),
                last_non_reference_id: None,
                peak_active_slots: 0,
                peak_active_references: 0,
                frame_sorter: FrameSorter::default(),
                emitted_pocs: Vec::new(),
                emitted_bit_depths: Vec::new(),
                decoded_pictures: Vec::new(),
                param_updates: Vec::new(),
                active_session_params: None,
                session_recreations: 0,
            }
        }

        fn execute(&mut self, instructions: Vec<DecoderInstructionH265>) {
            let usage = vk::VideoDecodeUsageInfoKHR::default();
            for instr in instructions {
                match instr {
                    DecoderInstructionH265::Vps(vps) => {
                        let param = H265ParameterSet::Vps(vps);
                        assert!(
                            H265Codec::session_params_from_parameter_set(&param, usage)
                                .unwrap()
                                .is_none()
                        );
                        let tag = match H265Codec::insert_parameter_set(&mut self.store, param)
                            .unwrap()
                        {
                            ParameterSetUpdate::Unchanged => "vps:unchanged",
                            ParameterSetUpdate::Add(_) => "vps:add",
                            ParameterSetUpdate::Replace(_) => "vps:replace",
                        };
                        self.param_updates.push(tag);
                    }
                    DecoderInstructionH265::Sps(sps) => {
                        let param = H265ParameterSet::Sps(sps);
                        let session_params =
                            H265Codec::session_params_from_parameter_set(&param, usage)
                                .unwrap()
                                .expect("SPS must produce SessionParams");
                        if self.active_session_params.is_none() {
                            self.max_dpb_slots = session_params.max_dpb_slots;
                            self.max_active_references = session_params.max_active_references;
                            self.active_session_params = Some(session_params);
                        }
                        let tag = match H265Codec::insert_parameter_set(&mut self.store, param)
                            .unwrap()
                        {
                            ParameterSetUpdate::Unchanged => "sps:unchanged",
                            ParameterSetUpdate::Add(_) => "sps:add",
                            ParameterSetUpdate::Replace(_) => "sps:replace",
                        };
                        self.param_updates.push(tag);
                    }
                    DecoderInstructionH265::Pps(pps) => {
                        let param = H265ParameterSet::Pps(pps);
                        assert!(H265Codec::requires_existing_session(&param));
                        let tag = match H265Codec::insert_parameter_set(&mut self.store, param)
                            .unwrap()
                        {
                            ParameterSetUpdate::Unchanged => "pps:unchanged",
                            ParameterSetUpdate::Add(_) => "pps:add",
                            ParameterSetUpdate::Replace(_) => "pps:replace",
                        };
                        self.param_updates.push(tag);
                    }
                    DecoderInstructionH265::Drop { reference_ids } => {
                        for ref_id in reference_ids {
                            if self.last_non_reference_id == Some(ref_id) {
                                self.last_non_reference_id = None;
                                continue;
                            }
                            let slot = self
                                .reference_id_to_dpb_slot
                                .remove(&ref_id)
                                .expect("dropped reference_id must exist in DPB");
                            assert_ne!(
                                self.slot_active_bitmap & (1 << slot),
                                0,
                                "dropped slot {slot} must be active"
                            );
                            self.slot_active_bitmap &= !(1 << slot);
                        }
                    }
                    DecoderInstructionH265::Decode {
                        decode_info,
                        reference_id,
                        reset_session,
                    } => {
                        assert!(self.max_dpb_slots > 0, "session must be initialized");
                        let picture_meta =
                            H265Codec::active_picture_meta(&self.store, &decode_info).unwrap();
                        let active_params =
                            H265Codec::session_params_for_picture(&self.store, &decode_info, usage)
                                .unwrap();

                        if reset_session {
                            let current = self.active_session_params.as_ref().unwrap();
                            let target = SessionParams::combine(current.clone(), active_params);
                            if !current.is_valid(&target) {
                                self.session_recreations += 1;
                                self.max_dpb_slots = target.max_dpb_slots;
                                self.max_active_references = target.max_active_references;
                                self.active_session_params = Some(target);
                            }
                            self.slot_active_bitmap = 0;
                            self.reference_id_to_dpb_slot.clear();
                            self.last_non_reference_id = None;
                        } else {
                            let current = self.active_session_params.as_ref().unwrap();
                            assert!(
                                H265Codec::is_profile_compatible(
                                    &current.profile_key,
                                    &active_params.profile_key
                                ),
                                "profile switched without session reset"
                            );
                        }

                        // Select DPB slot (exact same trailing_ones rule as DecodedPicturesBuffer)
                        // without committing its active bit before decode completes.
                        let new_slot = self.slot_active_bitmap.trailing_ones();
                        assert!(
                            new_slot < self.max_dpb_slots,
                            "DPB slot overflow: needed slot {new_slot} with max_dpb_slots={}",
                            self.max_dpb_slots
                        );
                        self.peak_active_slots = self
                            .peak_active_slots
                            .max(self.slot_active_bitmap.count_ones() + 1);

                        let setup_reference_info = H265Codec::setup_reference_info(&decode_info);
                        let references = H265Codec::reference_pictures(&decode_info);
                        assert!(
                            references.len() <= self.max_active_references as usize,
                            "active reference count {} exceeds max_active_references {}",
                            references.len(),
                            self.max_active_references
                        );
                        self.peak_active_references =
                            self.peak_active_references.max(references.len());

                        for &(ref_id, _) in &references {
                            let slot = *self
                                .reference_id_to_dpb_slot
                                .get(&ref_id)
                                .expect("active reference must exist in DPB map");
                            assert_ne!(
                                self.slot_active_bitmap & (1 << slot),
                                0,
                                "active reference slot {slot} must be marked active"
                            );
                        }

                        // Every slice segment offset must point to a 3-byte Annex B start code
                        // (`0x000001`) followed by the 2-byte HEVC NAL unit header.
                        for &offset in &decode_info.slice_segment_offsets {
                            let start = offset as usize;
                            assert_eq!(
                                &decode_info.bitstream[start..start + 3],
                                &[0x00, 0x00, 0x01],
                                "slice segment at offset {start} must begin with 3-byte start code 0x000001"
                            );
                        }

                        let pic_data = H265Codec::picture_info_data(
                            &decode_info,
                            reset_session,
                            &self.reference_id_to_dpb_slot,
                        )
                        .unwrap();

                        // Every non-0xFF slot index in RPS lists must refer to an active DPB slot.
                        for slot_idx in pic_data
                            .std_picture_info
                            .RefPicSetStCurrBefore
                            .iter()
                            .chain(pic_data.std_picture_info.RefPicSetStCurrAfter.iter())
                            .chain(pic_data.std_picture_info.RefPicSetLtCurr.iter())
                            .copied()
                        {
                            if slot_idx != NO_REFERENCE_PICTURE {
                                assert!(u32::from(slot_idx) < self.max_dpb_slots);
                                assert_ne!(self.slot_active_bitmap & (1 << slot_idx), 0);
                            }
                        }

                        if H265Codec::retains_reference_slot(&decode_info) {
                            self.slot_active_bitmap |= 1 << new_slot;
                            self.reference_id_to_dpb_slot
                                .insert(reference_id, new_slot as usize);
                            self.last_non_reference_id = None;
                        } else {
                            assert_eq!(self.slot_active_bitmap & (1 << new_slot), 0);
                            self.last_non_reference_id = Some(reference_id);
                        }

                        let metadata = H265Codec::decode_result_metadata(
                            &decode_info,
                            reset_session,
                            &picture_meta,
                        );
                        if metadata.output_frame {
                            for out in self.frame_sorter.put(DecodeResult {
                                frame: decode_info.pic_order_cnt_val,
                                metadata,
                            }) {
                                self.emitted_pocs.push(out.data);
                                self.emitted_bit_depths.push(out.metadata.bit_depth);
                            }
                        } else {
                            for out in self
                                .frame_sorter
                                .apply_flush_without_output(metadata.flush_behavior)
                            {
                                self.emitted_pocs.push(out.data);
                                self.emitted_bit_depths.push(out.metadata.bit_depth);
                            }
                        }

                        self.decoded_pictures.push(SimulatedDecodedPicture {
                            reset_session,
                            pixel_format: picture_meta.pixel_format,
                            std_picture_info: pic_data.std_picture_info,
                            setup_reference_info,
                            references,
                            slice_segment_offsets: pic_data.slice_segment_offsets,
                        });
                    }
                }
            }
        }

        fn flush(&mut self) {
            for out in self.frame_sorter.flush() {
                self.emitted_pocs.push(out.data);
                self.emitted_bit_depths.push(out.metadata.bit_depth);
            }
        }
    }

    fn parse_chunked(stream: &[u8], chunk_size: usize) -> Vec<crate::parser::h265::AccessUnitH265> {
        let mut parser = ParserH265::default();
        let mut aus = Vec::new();
        for chunk in stream.chunks(chunk_size) {
            aus.extend(parser.parse(chunk, None).unwrap());
        }
        aus.extend(parser.flush().unwrap());
        aus
    }

    #[test]
    fn dpb_slot_simulation_main8_bframes_opengop() {
        let aus = parse_chunked(MAIN8_OPENGOP, 256);
        assert_eq!(aus.len(), 30);

        let mut ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let instructions = compile_to_decoder_instructions_h265(&mut ref_ctx, aus).unwrap();

        let mut sim = SimulatedDpb::new();
        sim.execute(instructions);
        sim.flush();

        assert_eq!(sim.max_dpb_slots, 5);
        assert_eq!(sim.max_active_references, 4);
        assert!(sim.peak_active_slots <= 5);
        assert_eq!(sim.peak_active_references, 4);
        assert_eq!(sim.decoded_pictures.len(), 30);

        // Initial VPS/SPS/PPS are added; identical repeats at AU 12 are skipped as unchanged.
        assert_eq!(
            sim.param_updates,
            vec![
                "vps:add",
                "sps:add",
                "pps:add",
                "vps:unchanged",
                "sps:unchanged",
                "pps:unchanged",
            ]
        );

        // AU 0: IDR_N_LP (reset_session = true).
        let pic0 = &sim.decoded_pictures[0];
        assert!(pic0.reset_session);
        assert_eq!(pic0.std_picture_info.flags.IrapPicFlag(), 1);
        assert_eq!(pic0.std_picture_info.flags.IdrPicFlag(), 1);
        assert_eq!(pic0.std_picture_info.flags.IsReference(), 1);
        assert_eq!(pic0.setup_reference_info.flags.unused_for_reference(), 0);
        assert_eq!(pic0.std_picture_info.PicOrderCntVal, 0);
        assert!(pic0.references.is_empty());
        assert_eq!(pic0.slice_segment_offsets, &[0]);
        assert_eq!(
            pic0.std_picture_info.RefPicSetStCurrBefore,
            [NO_REFERENCE_PICTURE; 8]
        );
        assert_eq!(
            pic0.std_picture_info.RefPicSetStCurrAfter,
            [NO_REFERENCE_PICTURE; 8]
        );
        assert_eq!(
            pic0.std_picture_info.RefPicSetLtCurr,
            [NO_REFERENCE_PICTURE; 8]
        );

        // AU 3: TRAIL_N (non-reference B-frame, POC 1).
        let pic3 = &sim.decoded_pictures[3];
        assert!(!pic3.reset_session);
        assert_eq!(pic3.std_picture_info.flags.IrapPicFlag(), 0);
        assert_eq!(pic3.std_picture_info.flags.IdrPicFlag(), 0);
        assert_eq!(pic3.std_picture_info.flags.IsReference(), 0);
        assert_eq!(pic3.setup_reference_info.flags.unused_for_reference(), 1);
        assert_eq!(pic3.std_picture_info.PicOrderCntVal, 1);
        assert_eq!(pic3.references.len(), 3);
        assert_ne!(
            pic3.std_picture_info.RefPicSetStCurrBefore[0],
            NO_REFERENCE_PICTURE
        );
        assert_eq!(
            pic3.std_picture_info.RefPicSetStCurrBefore[1],
            NO_REFERENCE_PICTURE
        );
        assert_ne!(
            pic3.std_picture_info.RefPicSetStCurrAfter[0],
            NO_REFERENCE_PICTURE
        );
        assert_ne!(
            pic3.std_picture_info.RefPicSetStCurrAfter[1],
            NO_REFERENCE_PICTURE
        );
        assert_eq!(
            pic3.std_picture_info.RefPicSetStCurrAfter[2],
            NO_REFERENCE_PICTURE
        );

        // AU 12: Open-GOP CRA (NoRaslOutputFlag == 0 -> reset_session = false, StFoll passed).
        let pic12 = &sim.decoded_pictures[12];
        assert!(!pic12.reset_session);
        assert_eq!(pic12.std_picture_info.flags.IrapPicFlag(), 1);
        assert_eq!(pic12.std_picture_info.flags.IdrPicFlag(), 0);
        assert_eq!(pic12.std_picture_info.flags.IsReference(), 1);
        assert_eq!(pic12.std_picture_info.PicOrderCntVal, 15);
        assert_eq!(pic12.std_picture_info.NumBitsForSTRefPicSetInSlice, 24);
        assert_eq!(
            pic12.std_picture_info.RefPicSetStCurrBefore,
            [NO_REFERENCE_PICTURE; 8]
        );
        assert_eq!(
            pic12.std_picture_info.RefPicSetStCurrAfter,
            [NO_REFERENCE_PICTURE; 8]
        );
        let st_foll_pocs: Vec<i32> = pic12
            .references
            .iter()
            .map(|(_, r)| r.PicOrderCntVal)
            .collect();
        assert_eq!(st_foll_pocs, vec![11, 9, 7, 5]);

        // Output POC order must be strictly 0..30.
        assert_eq!(sim.emitted_pocs, (0..30).collect::<Vec<_>>());
    }

    #[test]
    fn dpb_slot_simulation_main8_nvenc() {
        let aus = parse_chunked(MAIN8_NVENC, 128);
        assert_eq!(aus.len(), 30);

        let mut ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let instructions = compile_to_decoder_instructions_h265(&mut ref_ctx, aus).unwrap();

        let mut sim = SimulatedDpb::new();
        sim.execute(instructions);
        sim.flush();

        assert_eq!(sim.max_dpb_slots, 6);
        assert_eq!(sim.max_active_references, 5);
        assert!(sim.peak_active_slots <= 6);
        assert_eq!(sim.decoded_pictures.len(), 30);

        // Verify VUI HRD presence flag is cleared because pHrdParameters is null.
        let (_, vk_sps) = sim.store.sps.get(&(0, 0)).expect("SPS (0,0) stored");
        assert!(!vk_sps.sps.pSequenceParameterSetVui.is_null());
        let std_vui = unsafe { &*vk_sps.sps.pSequenceParameterSetVui };
        assert!(std_vui.pHrdParameters.is_null());
        assert_eq!(std_vui.flags.vui_hrd_parameters_present_flag(), 0);

        // Second IDR at AU 15 resets session and flushes FrameSorter.
        assert!(sim.decoded_pictures[0].reset_session);
        assert!(sim.decoded_pictures[15].reset_session);
        assert_eq!(
            sim.decoded_pictures[15].std_picture_info.flags.IdrPicFlag(),
            1
        );
        assert!(sim.decoded_pictures[15].references.is_empty());

        let expected: Vec<i32> = (0..15).chain(0..15).collect();
        assert_eq!(sim.emitted_pocs, expected);
    }

    #[test]
    fn cra_seek_skips_rasl_and_resets_dpb() {
        let aus = parse_chunked(MAIN8_OPENGOP, 512);
        let seek_aus = aus.into_iter().skip(12).collect::<Vec<_>>();
        assert_eq!(seek_aus.len(), 18);

        let mut ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let instructions = compile_to_decoder_instructions_h265(&mut ref_ctx, seek_aus).unwrap();

        let mut sim = SimulatedDpb::new();
        sim.execute(instructions);
        sim.flush();

        // 18 AUs starting at CRA (AU 12) minus 3 skipped RASL pictures (AU 13..=15) = 15 decoded.
        assert_eq!(sim.decoded_pictures.len(), 15);

        // First decoded picture is CRA with NoRaslOutputFlag == 1 -> reset_session = true, no refs.
        let cra = &sim.decoded_pictures[0];
        assert!(cra.reset_session);
        assert_eq!(cra.std_picture_info.flags.IrapPicFlag(), 1);
        assert_eq!(cra.std_picture_info.flags.IdrPicFlag(), 0);
        assert_eq!(cra.std_picture_info.PicOrderCntVal, 15);
        assert!(cra.references.is_empty());

        // Next decoded picture is AU 16 (TRAIL_R, POC 18) referencing CRA (POC 15) in DPB slot 0.
        let trail = &sim.decoded_pictures[1];
        assert!(!trail.reset_session);
        assert_eq!(trail.std_picture_info.PicOrderCntVal, 18);
        assert_eq!(trail.references.len(), 1);
        assert_eq!(trail.references[0].1.PicOrderCntVal, 15);
        assert_eq!(trail.std_picture_info.RefPicSetStCurrBefore[0], 0);
        assert_eq!(
            trail.std_picture_info.RefPicSetStCurrBefore[1],
            NO_REFERENCE_PICTURE
        );

        assert_eq!(sim.emitted_pocs, (15..30).collect::<Vec<_>>());
    }

    #[test]
    fn dpb_slot_simulation_main10() {
        let aus = parse_chunked(MAIN10, 192);
        assert_eq!(aus.len(), 30);

        let mut ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let instructions = compile_to_decoder_instructions_h265(&mut ref_ctx, aus).unwrap();

        let mut sim = SimulatedDpb::new();
        sim.execute(instructions);
        sim.flush();

        let session = sim
            .active_session_params
            .as_ref()
            .expect("Main10 session must be initialized");
        assert_eq!(
            session.profile_key.profile_idc,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
        );
        assert_eq!(
            session.profile_info.profile_info.luma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );
        assert_eq!(
            session.profile_info.profile_info.chroma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );
        assert_eq!(
            session.profile_info.profile_info.chroma_subsampling,
            vk::VideoChromaSubsamplingFlagsKHR::TYPE_420
        );
        assert_eq!(sim.session_recreations, 0);
        assert_eq!(sim.max_dpb_slots, 5);
        assert_eq!(sim.max_active_references, 4);
        assert!(sim.peak_active_slots <= 5);
        assert_eq!(sim.decoded_pictures.len(), 30);
        assert!(
            sim.decoded_pictures
                .iter()
                .all(|p| p.pixel_format == PixelFormat::P010)
        );
        assert_eq!(sim.emitted_pocs, (0..30).collect::<Vec<_>>());
        assert_eq!(sim.emitted_bit_depths, vec![10; 30]);
    }

    #[test]
    fn profile_selection_and_unsupported_profile_rejection() {
        let usage = vk::VideoDecodeUsageInfoKHR::default();

        // Main10 fixture must select STD_VIDEO_H265_PROFILE_IDC_MAIN_10 with TYPE_10 bit depths.
        let mut main10_parser = ParserH265::default();
        let _ = main10_parser.parse(MAIN10, None).unwrap();
        let _ = main10_parser.flush().unwrap();
        let main10_sps = main10_parser
            .nal_parser()
            .get_sps(0)
            .unwrap()
            .as_ref()
            .clone();
        let main10_params = H265Codec::session_params_from_parameter_set(
            &H265ParameterSet::Sps(Arc::new(main10_sps.clone())),
            usage,
        )
        .unwrap()
        .expect("Main10 SPS must produce SessionParams");
        assert_eq!(
            main10_params.profile_key.profile_idc,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
        );
        assert_eq!(
            main10_params.profile_info.profile_info.luma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );
        assert_eq!(
            main10_params.profile_info.profile_info.chroma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_10
        );

        // 10-bit 4:2:0 with profile_idc = 0 and general_profile_compatibility_flag[2] = 1 (bit 29)
        // must select Main10 and map StdVideoH265ProfileTierLevel to MAIN_10.
        {
            let mut sps = main10_sps.clone();
            sps.profile_tier_level.general_profile_idc = 0;
            sps.profile_tier_level.general_profile_compatibility_flags = 1 << 29;
            let params = H265Codec::session_params_from_parameter_set(
                &H265ParameterSet::Sps(Arc::new(sps.clone())),
                usage,
            )
            .unwrap()
            .expect("Main10 compat flag 2 must produce SessionParams");
            assert_eq!(
                params.profile_key.profile_idc,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
            );
            let vk_sps = VkH265SequenceParameterSet::from_parsed(&sps);
            let ptl = unsafe { &*vk_sps.sps.pProfileTierLevel };
            assert_eq!(
                ptl.general_profile_idc,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
            );
        }

        // 10-bit 4:2:0 Format Range Extensions with Main10 compat flag[2] = 1 (bit 29) is accepted.
        {
            let mut sps = main10_sps.clone();
            sps.profile_tier_level.general_profile_idc = 4;
            sps.profile_tier_level.general_profile_compatibility_flags = 1 << 29;
            let params = H265Codec::session_params_from_parameter_set(
                &H265ParameterSet::Sps(Arc::new(sps)),
                usage,
            )
            .unwrap()
            .expect("RExt with Main10 compat flag 2 must select Main10");
            assert_eq!(
                params.profile_key.profile_idc,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10
            );
        }

        // 10-bit 4:2:0 without Main10 profile_idc or compat flag 2 must return UnsupportedProfile.
        for (profile_idc, compat_flags) in [(4u8, 0u32), (1, 0), (0, 1 << 30), (3, 0)] {
            let mut sps = main10_sps.clone();
            sps.profile_tier_level.general_profile_idc = profile_idc;
            sps.profile_tier_level.general_profile_compatibility_flags = compat_flags;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }

        // 10-bit non-4:2:0 chroma formats must return UnsupportedProfile.
        for chroma_format_idc in [0u8, 2, 3] {
            let mut sps = main10_sps.clone();
            sps.chroma_format_idc = chroma_format_idc;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }

        // Base valid Main 8-bit 4:2:0 SPS.
        let mut main8_parser = ParserH265::default();
        let _ = main8_parser.parse(MAIN8_OPENGOP, None).unwrap();
        let _ = main8_parser.flush().unwrap();
        let base_sps = main8_parser
            .nal_parser()
            .get_sps(0)
            .unwrap()
            .as_ref()
            .clone();

        let main8_params = H265Codec::session_params_from_parameter_set(
            &H265ParameterSet::Sps(Arc::new(base_sps.clone())),
            usage,
        )
        .unwrap()
        .expect("Main 8-bit SPS must produce SessionParams");
        assert_eq!(
            main8_params.profile_key.profile_idc,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
        );
        assert_eq!(
            main8_params.profile_info.profile_info.luma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_8
        );
        assert_eq!(
            main8_params.profile_info.profile_info.chroma_bit_depth,
            vk::VideoComponentBitDepthFlagsKHR::TYPE_8
        );

        // Non-4:2:0 chroma formats (4:0:0, 4:2:2, 4:4:4) and separate_colour_plane_flag.
        for chroma_format_idc in [0u8, 2, 3] {
            let mut sps = base_sps.clone();
            sps.chroma_format_idc = chroma_format_idc;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }
        {
            let mut sps = base_sps.clone();
            sps.separate_colour_plane_flag = true;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }

        // Mixed or unsupported bit depths (8/10, 10/8, 9/9, 12/12) must return UnsupportedProfile.
        for (luma_minus8, chroma_minus8) in [(2u8, 0u8), (0, 2), (1, 1), (4, 4)] {
            let mut sps = main10_sps.clone();
            sps.bit_depth_luma_minus8 = luma_minus8;
            sps.bit_depth_chroma_minus8 = chroma_minus8;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }

        // Non-Main-compatible 8-bit profile IDC (Format Range Extensions, no Main compat bit).
        {
            let mut sps = base_sps.clone();
            sps.profile_tier_level.general_profile_idc = 4;
            sps.profile_tier_level.general_profile_compatibility_flags = 0;
            assert!(matches!(
                H265Codec::session_params_from_parameter_set(
                    &H265ParameterSet::Sps(Arc::new(sps)),
                    usage
                ),
                Err(VulkanDecoderError::UnsupportedProfile(_))
            ));
        }

        // 8-bit 4:2:0 stream tagged Main10 with general_profile_compatibility_flag[1] = 1 (bit 30)
        // is Main-compatible and accepted as Main.
        {
            let mut sps = base_sps.clone();
            sps.profile_tier_level.general_profile_idc = 2;
            sps.profile_tier_level.general_profile_compatibility_flags = 1 << 30;
            let params = H265Codec::session_params_from_parameter_set(
                &H265ParameterSet::Sps(Arc::new(sps)),
                usage,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                params.profile_key.profile_idc,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
            );
        }

        // Main Still Picture (profile_idc = 3) with 8-bit 4:2:0 is a strict subset of Main.
        {
            let mut sps = base_sps;
            sps.profile_tier_level.general_profile_idc = 3;
            sps.profile_tier_level.general_profile_compatibility_flags = 0;
            let params = H265Codec::session_params_from_parameter_set(
                &H265ParameterSet::Sps(Arc::new(sps)),
                usage,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                params.profile_key.profile_idc,
                vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
            );
        }
    }

    #[test]
    fn session_switching_between_8bit_and_10bit_and_caps_plumbing() {
        use crate::backends::vulkan::vulkan_device::caps::NativeDecodeH265Capabilities;

        let usage = vk::VideoDecodeUsageInfoKHR::default();
        let mut p8 = ParserH265::default();
        let _ = p8.parse(MAIN8_OPENGOP, None).unwrap();
        let _ = p8.flush().unwrap();
        let sps8 = p8.nal_parser().get_sps(0).unwrap().as_ref().clone();
        let pps8 = p8.nal_parser().get_pps(0).unwrap().as_ref().clone();

        let mut p10 = ParserH265::default();
        let _ = p10.parse(MAIN10, None).unwrap();
        let _ = p10.flush().unwrap();
        let mut sps10 = p10.nal_parser().get_sps(0).unwrap().as_ref().clone();
        let mut pps10 = p10.nal_parser().get_pps(0).unwrap().as_ref().clone();

        // Give 8-bit SPS a larger resolution and higher level to verify profile switch replaces
        // rather than merging incompatible profile limits.
        let mut big_sps8 = sps8.clone();
        big_sps8.pic_width_in_luma_samples = 3840;
        big_sps8.pic_height_in_luma_samples = 2160;
        big_sps8.profile_tier_level.general_level_idc = 153; // Level 5.1

        let params8 = H265Codec::session_params_from_parameter_set(
            &H265ParameterSet::Sps(Arc::new(big_sps8)),
            usage,
        )
        .unwrap()
        .unwrap();
        let params10 = H265Codec::session_params_from_parameter_set(
            &H265ParameterSet::Sps(Arc::new(sps10.clone())),
            usage,
        )
        .unwrap()
        .unwrap();

        // Main and Main10 profiles are mutually incompatible -> session must be recreated on switch.
        assert!(H265Codec::is_profile_compatible(
            &params8.profile_key,
            &params8.profile_key
        ));
        assert!(H265Codec::is_profile_compatible(
            &params10.profile_key,
            &params10.profile_key
        ));
        assert!(!H265Codec::is_profile_compatible(
            &params8.profile_key,
            &params10.profile_key
        ));
        assert!(!H265Codec::is_profile_compatible(
            &params10.profile_key,
            &params8.profile_key
        ));
        assert!(!params8.is_valid(&params10));
        assert!(!params10.is_valid(&params8));

        // Combining across an 8-bit -> 10-bit switch adopts the new profile's extent and level.
        let switched_to_10 = SessionParams::combine(params8.clone(), params10.clone());
        assert_eq!(switched_to_10.profile_key, params10.profile_key);
        assert_eq!(switched_to_10.max_coded_extent, params10.max_coded_extent);
        assert_eq!(switched_to_10.level_idc, params10.level_idc);
        assert!(!params8.is_valid(&switched_to_10));

        // Switching back 10-bit -> 8-bit also requires session recreation.
        let switched_to_8 = SessionParams::combine(params10.clone(), params8.clone());
        assert_eq!(switched_to_8.profile_key, params8.profile_key);
        assert_eq!(switched_to_8.max_coded_extent, params8.max_coded_extent);
        assert!(!params10.is_valid(&switched_to_8));

        // all_vk_parameters filters SPS/PPS to the active profile when store holds both 8-bit & 10-bit.
        sps10.sps_seq_parameter_set_id = 1;
        pps10.pps_seq_parameter_set_id = 1;
        pps10.pps_pic_parameter_set_id = 1;
        let mut store = H265ParameterSetStore::default();
        H265Codec::insert_parameter_set(&mut store, H265ParameterSet::Sps(Arc::new(sps8))).unwrap();
        H265Codec::insert_parameter_set(&mut store, H265ParameterSet::Pps(Arc::new(pps8))).unwrap();
        H265Codec::insert_parameter_set(&mut store, H265ParameterSet::Sps(Arc::new(sps10)))
            .unwrap();
        H265Codec::insert_parameter_set(&mut store, H265ParameterSet::Pps(Arc::new(pps10)))
            .unwrap();

        let main_vk = H265Codec::all_vk_parameters(&store, &params8.profile_key);
        assert_eq!(main_vk.sps.len(), 1);
        assert_eq!(main_vk.sps[0].sps_seq_parameter_set_id, 0);
        assert_eq!(main_vk.sps[0].bit_depth_luma_minus8, 0);
        assert_eq!(main_vk.pps.len(), 1);
        assert_eq!(main_vk.pps[0].pps_pic_parameter_set_id, 0);

        let main10_vk = H265Codec::all_vk_parameters(&store, &params10.profile_key);
        assert_eq!(main10_vk.sps.len(), 1);
        assert_eq!(main10_vk.sps[0].sps_seq_parameter_set_id, 1);
        assert_eq!(main10_vk.sps[0].bit_depth_luma_minus8, 2);
        assert_eq!(main10_vk.pps.len(), 1);
        assert_eq!(main10_vk.pps[0].pps_pic_parameter_set_id, 1);

        // Full concatenated stream simulation: 8-bit -> 10-bit -> 8-bit (at IDRs) triggers 2 session
        // recreations and emits 8-bit then 10-bit then 8-bit frames cleanly.
        let mut concat = Vec::with_capacity(MAIN8_OPENGOP.len() + MAIN10.len() + MAIN8_NVENC.len());
        concat.extend_from_slice(MAIN8_OPENGOP);
        concat.extend_from_slice(MAIN10);
        concat.extend_from_slice(MAIN8_NVENC);
        let concat_aus = parse_chunked(&concat, 512);
        assert_eq!(concat_aus.len(), 90);

        let mut ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let instructions = compile_to_decoder_instructions_h265(&mut ref_ctx, concat_aus).unwrap();
        let mut sim = SimulatedDpb::new();
        sim.execute(instructions);
        sim.flush();

        assert_eq!(sim.decoded_pictures.len(), 90);
        assert_eq!(sim.session_recreations, 2);
        assert!(sim.decoded_pictures[30].reset_session);
        assert!(sim.decoded_pictures[60].reset_session);
        assert_eq!(sim.emitted_bit_depths.len(), 90);
        assert!(sim.emitted_bit_depths[..30].iter().all(|&b| b == 8));
        assert!(sim.emitted_bit_depths[30..60].iter().all(|&b| b == 10));
        assert!(sim.emitted_bit_depths[60..90].iter().all(|&b| b == 8));

        // Switching from 10-bit to an 8-bit CRA (without an EOS NALU) must force
        // NoRaslOutputFlag = 1 (reset_session = true), skip its RASL pictures, and recreate the
        // session cleanly.
        let main10_aus = parse_chunked(MAIN10, 512);
        let main8_from_cra: Vec<_> = parse_chunked(MAIN8_OPENGOP, 512)
            .into_iter()
            .skip(12)
            .collect();
        let mut cra_switch_aus = main10_aus;
        cra_switch_aus.extend(main8_from_cra);
        let mut cra_ref_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        let cra_instructions =
            compile_to_decoder_instructions_h265(&mut cra_ref_ctx, cra_switch_aus).unwrap();
        let mut cra_sim = SimulatedDpb::new();
        cra_sim.execute(cra_instructions);
        cra_sim.flush();
        // 30 Main10 frames + (18 AUs from CRA minus 3 skipped RASL) = 45 decoded frames.
        assert_eq!(cra_sim.decoded_pictures.len(), 45);
        assert_eq!(cra_sim.session_recreations, 1);
        assert!(cra_sim.decoded_pictures[30].reset_session);
        assert!(cra_sim.decoded_pictures[30].references.is_empty());
        assert!(cra_sim.emitted_bit_depths[..30].iter().all(|&b| b == 10));
        assert!(cra_sim.emitted_bit_depths[30..45].iter().all(|&b| b == 8));

        // Capabilities plumbing: Main (NV12) and Main10 (P010) profile lookup and user_facing().
        let make_profile_caps =
            |format: vk::Format, max_w: u32, max_level: u32| NativeDecodeProfileCapabilities::<
                H265Codec,
            > {
                video_capabilities: vk::VideoCapabilitiesKHR::default()
                    .min_coded_extent(vk::Extent2D {
                        width: 64,
                        height: 64,
                    })
                    .max_coded_extent(vk::Extent2D {
                        width: max_w,
                        height: 4320,
                    }),
                decode_capabilities: vk::VideoDecodeCapabilitiesKHR::default(),
                codec_decode_capabilities: vk::VideoDecodeH265CapabilitiesKHR::default()
                    .max_level_idc(max_level),
                dpb_format_properties: vk::VideoFormatPropertiesKHR::default().format(format),
                dst_format_properties: None,
            };

        let caps_both = NativeDecodeH265Capabilities {
            main: Some(make_profile_caps(
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                8192,
                vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
            )),
            main10: Some(make_profile_caps(
                vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                4096,
                vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
            )),
        };

        assert!(H265Codec::has_any_decode_profile(&caps_both));
        let main_caps =
            H265Codec::decode_profile_capabilities(&caps_both, &params8.profile_key).unwrap();
        assert_eq!(
            main_caps.dpb_format_properties.format,
            vk::Format::G8_B8R8_2PLANE_420_UNORM
        );
        let main10_caps =
            H265Codec::decode_profile_capabilities(&caps_both, &params10.profile_key).unwrap();
        assert_eq!(
            main10_caps.dpb_format_properties.format,
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
        );

        let public_caps = caps_both.user_facing();
        assert_eq!(public_caps.main_profile.unwrap().max_width, 8192);
        assert_eq!(public_caps.main_profile.unwrap().max_level_idc, 186);
        assert_eq!(public_caps.main10_profile.unwrap().max_width, 4096);
        assert_eq!(public_caps.main10_profile.unwrap().max_level_idc, 153);

        // Main-only device refuses Main10 profile lookup; empty caps reports has_any_decode_profile = false.
        let caps_main_only = NativeDecodeH265Capabilities {
            main: caps_both.main.clone(),
            main10: None,
        };
        assert!(H265Codec::has_any_decode_profile(&caps_main_only));
        assert!(
            H265Codec::decode_profile_capabilities(&caps_main_only, &params8.profile_key).is_some()
        );
        assert!(
            H265Codec::decode_profile_capabilities(&caps_main_only, &params10.profile_key)
                .is_none()
        );
        assert!(caps_main_only.user_facing().main10_profile.is_none());

        let caps_none = NativeDecodeH265Capabilities {
            main: None,
            main10: None,
        };
        assert!(!H265Codec::has_any_decode_profile(&caps_none));

        // PixelFormat byte sizes for NV12 and P010LE.
        assert_eq!(PixelFormat::Nv12.bit_depth(), 8);
        assert_eq!(PixelFormat::Nv12.bytes_per_sample(), 1);
        assert_eq!(PixelFormat::Nv12.y_plane_byte_size(352, 288), Some(101_376));
        assert_eq!(PixelFormat::Nv12.frame_byte_size(352, 288), Some(152_064));

        assert_eq!(PixelFormat::P010.bit_depth(), 10);
        assert_eq!(PixelFormat::P010.bytes_per_sample(), 2);
        assert_eq!(PixelFormat::P010.y_plane_byte_size(352, 288), Some(202_752));
        assert_eq!(PixelFormat::P010.frame_byte_size(352, 288), Some(304_128));
        assert_eq!(PixelFormat::P010.frame_byte_size(351, 288), None);
        assert_eq!(
            PixelFormat::P010.frame_byte_size(u32::MAX - 1, u32::MAX - 1),
            None
        );
    }

    #[test]
    fn std_video_h265_parameter_structs_and_store_updates() {
        let mut parser = ParserH265::default();
        let _ = parser.parse(MAIN8_OPENGOP, None).unwrap();
        let _ = parser.flush().unwrap();

        let vps = parser.nal_parser().get_vps(0).unwrap().as_ref().clone();
        let mut sps = parser.nal_parser().get_sps(0).unwrap().as_ref().clone();
        let mut pps = parser.nal_parser().get_pps(0).unwrap().as_ref().clone();

        // PPS before SPS must fail with InvalidInputData (unknown SPS), never panic.
        let mut store = H265ParameterSetStore::default();
        assert!(matches!(
            H265Codec::insert_parameter_set(
                &mut store,
                H265ParameterSet::Pps(Arc::new(pps.clone()))
            ),
            Err(VulkanDecoderError::InvalidInputData(_))
        ));

        // VPS conversion checks.
        let vk_vps = VkH265VideoParameterSet::from_parsed(&vps);
        assert_eq!(vk_vps.vps.vps_video_parameter_set_id, 0);
        assert!(!vk_vps.vps.pProfileTierLevel.is_null());
        assert!(!vk_vps.vps.pDecPicBufMgr.is_null());
        assert!(vk_vps.vps.pHrdParameters.is_null());
        let ptl = unsafe { &*vk_vps.vps.pProfileTierLevel };
        assert_eq!(
            ptl.general_profile_idc,
            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
        );
        assert_eq!(
            ptl.general_level_idc,
            vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0
        );

        // SPS with default scaling lists (enabled without explicit data), short-term RPS,
        // long-term ref pics, and conformance window cropping.
        sps.sps_video_parameter_set_id = 3;
        sps.scaling_list_enabled_flag = true;
        sps.sps_scaling_list_data_present_flag = false;
        sps.scaling_lists = None;
        sps.conformance_window = Some(ConformanceWindow {
            left_offset: 4,
            right_offset: 6,
            top_offset: 2,
            bottom_offset: 8,
        });
        sps.short_term_ref_pic_sets = vec![ShortTermRefPicSet {
            inter_ref_pic_set_prediction_flag: true,
            delta_idx_minus1: 1,
            delta_rps_sign: true,
            abs_delta_rps_minus1: 3,
            used_by_curr_pic_flag_mask: 0b0101,
            use_delta_flag_mask: 0b0111,
            num_delta_pocs_of_ref_rps_idx: 3,
            num_negative_pics: 2,
            num_positive_pics: 1,
            delta_poc_s0: [-1, -2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            used_by_curr_pic_s0: [
                true, false, false, false, false, false, false, false, false, false, false, false,
                false, false, false, false,
            ],
            delta_poc_s1: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            used_by_curr_pic_s1: [
                true, false, false, false, false, false, false, false, false, false, false, false,
                false, false, false, false,
            ],
            delta_poc_s0_minus1: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            delta_poc_s1_minus1: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }];
        sps.long_term_ref_pics_present_flag = true;
        sps.long_term_ref_pics = vec![
            LongTermRefPicSps {
                poc_lsb: 10,
                used_by_curr_pic: true,
            },
            LongTermRefPicSps {
                poc_lsb: 22,
                used_by_curr_pic: false,
            },
            LongTermRefPicSps {
                poc_lsb: 35,
                used_by_curr_pic: true,
            },
        ];

        let vk_sps = VkH265SequenceParameterSet::from_parsed(&sps);
        assert_eq!(vk_sps.sps.flags.scaling_list_enabled_flag(), 1);
        assert_eq!(vk_sps.sps.flags.sps_scaling_list_data_present_flag(), 0);
        assert!(!vk_sps.sps.pScalingLists.is_null());
        let std_sl = unsafe { &*vk_sps.sps.pScalingLists };
        assert_eq!(std_sl.ScalingList4x4[0], [16; 16]);
        assert_eq!(std_sl.ScalingListDCCoef16x16, [16; 6]);

        assert_eq!(vk_sps.sps.num_short_term_ref_pic_sets, 1);
        assert!(!vk_sps.sps.pShortTermRefPicSet.is_null());
        let std_st_rps = unsafe { &*vk_sps.sps.pShortTermRefPicSet };
        assert_eq!(std_st_rps.flags.inter_ref_pic_set_prediction_flag(), 1);
        assert_eq!(std_st_rps.flags.delta_rps_sign(), 1);
        assert_eq!(std_st_rps.delta_idx_minus1, 1);
        assert_eq!(std_st_rps.abs_delta_rps_minus1, 3);
        assert_eq!(std_st_rps.used_by_curr_pic_flag, 0b0101);
        assert_eq!(std_st_rps.use_delta_flag, 0b0111);
        assert_eq!(std_st_rps.used_by_curr_pic_s0_flag, 0b01);
        assert_eq!(std_st_rps.used_by_curr_pic_s1_flag, 0b1);
        assert_eq!(std_st_rps.num_negative_pics, 2);
        assert_eq!(std_st_rps.num_positive_pics, 1);

        assert_eq!(vk_sps.sps.num_long_term_ref_pics_sps, 3);
        assert!(!vk_sps.sps.pLongTermRefPicsSps.is_null());
        let std_lt = unsafe { &*vk_sps.sps.pLongTermRefPicsSps };
        assert_eq!(std_lt.used_by_curr_pic_lt_sps_flag, 0b101);
        assert_eq!(std_lt.lt_ref_pic_poc_lsb_sps[0], 10);
        assert_eq!(std_lt.lt_ref_pic_poc_lsb_sps[1], 22);
        assert_eq!(std_lt.lt_ref_pic_poc_lsb_sps[2], 35);

        // Insert SPS, then PPS with tiles and custom scaling lists -> picks up vps_id = 3 from SPS.
        assert!(matches!(
            H265Codec::insert_parameter_set(
                &mut store,
                H265ParameterSet::Sps(Arc::new(sps.clone()))
            )
            .unwrap(),
            ParameterSetUpdate::Add(_)
        ));
        pps.tiles_enabled_flag = true;
        pps.tiles = TileParams {
            num_tile_columns_minus1: 1,
            num_tile_rows_minus1: 1,
            uniform_spacing_flag: false,
            column_width_minus1: vec![2],
            row_height_minus1: vec![3],
            loop_filter_across_tiles_enabled_flag: true,
        };
        pps.pps_scaling_list_data_present_flag = true;
        pps.scaling_lists = Some(ScalingLists::default_lists());

        assert!(matches!(
            H265Codec::insert_parameter_set(&mut store, H265ParameterSet::Pps(Arc::new(pps)))
                .unwrap(),
            ParameterSetUpdate::Add(_)
        ));
        let (_, vk_pps) = store.pps.get(&(3, 0, 0)).expect("PPS keyed by (3, 0, 0)");
        assert_eq!(vk_pps.pps.sps_video_parameter_set_id, 3);
        assert_eq!(vk_pps.pps.flags.tiles_enabled_flag(), 1);
        assert_eq!(vk_pps.pps.column_width_minus1[0], 2);
        assert_eq!(vk_pps.pps.row_height_minus1[0], 3);
        assert!(!vk_pps.pps.pScalingLists.is_null());

        // Check active_picture_meta conformance crop offsets (4:2:0 -> SubWidthC=2, SubHeightC=2).
        let dummy_decode_info = Box::new(DecodeInformationH265 {
            bitstream: vec![0, 0, 0, 1, 0x28, 0x01],
            slice_segment_offsets: vec![0],
            vps_id: 3,
            sps_id: 0,
            pps_id: 0,
            pic_order_cnt_val: 0,
            is_irap: true,
            is_idr: true,
            is_reference: true,
            short_term_ref_pic_set_sps_flag: false,
            num_bits_for_st_ref_pic_set_in_slice: 0,
            num_delta_pocs_of_ref_rps_idx: 0,
            ref_pic_set_st_curr_before: Vec::new(),
            ref_pic_set_st_curr_after: Vec::new(),
            ref_pic_set_lt_curr: Vec::new(),
            reference_pictures: Vec::new(),
            pts: None,
            max_num_reorder_frames: 0,
            flush_behavior: FrameFlushBehavior::FlushAndEmitImmediately,
            pic_output_flag: true,
            no_output_of_prior_pics: false,
        });
        let meta = H265Codec::active_picture_meta(&store, &dummy_decode_info).unwrap();
        assert_eq!(
            meta.coded_extent,
            vk::Extent2D {
                width: 352,
                height: 288
            }
        );
        assert_eq!(
            meta.cropped_extent,
            vk::Extent2D {
                width: 352 - 2 * (4 + 6),
                height: 288 - 2 * (2 + 8),
            }
        );
        assert_eq!(meta.crop_offset, vk::Offset2D { x: 8, y: 4 });

        // Modifying SPS with same (vps_id, sps_id) triggers ParameterSetUpdate::Replace.
        let mut modified_sps = sps;
        modified_sps.pic_width_in_luma_samples = 640;
        assert!(matches!(
            H265Codec::insert_parameter_set(
                &mut store,
                H265ParameterSet::Sps(Arc::new(modified_sps))
            )
            .unwrap(),
            ParameterSetUpdate::Replace(_)
        ));
    }

    #[test]
    fn hvcc_bytestream_format_roundtrip() {
        let annexb_aus = parse_chunked(MAIN8_OPENGOP, 256);

        // Convert all NALUs from Annex B to 4-byte length-prefixed HVCC stream.
        let mut hvcc_bytes = Vec::new();
        for au in &annexb_aus {
            for nalu in &au.nalus {
                let raw = nalu.raw_bytes.as_ref();
                let payload = if raw.starts_with(&[0, 0, 0, 1]) {
                    &raw[4..]
                } else if raw.starts_with(&[0, 0, 1]) {
                    &raw[3..]
                } else {
                    raw
                };
                hvcc_bytes.extend_from_slice(&(payload.len() as u32).to_be_bytes());
                hvcc_bytes.extend_from_slice(payload);
            }
        }

        let mut hvcc_parser = ParserH265::with_options(ParserOptionsH265 {
            input_format: InputBytestreamFormatH265::Hvcc {
                prefix_length: HvccPrefixLength::Bytes4,
            },
        });
        let mut hvcc_aus = Vec::new();
        for chunk in hvcc_bytes.chunks(137) {
            hvcc_aus.extend(hvcc_parser.parse(chunk, None).unwrap());
        }
        hvcc_aus.extend(hvcc_parser.flush().unwrap());

        assert_eq!(hvcc_aus.len(), annexb_aus.len());
        for (a, b) in annexb_aus.iter().zip(hvcc_aus.iter()) {
            assert_eq!(
                a.slice_bitstream_and_offsets(),
                b.slice_bitstream_and_offsets()
            );
        }
    }

    #[test]
    fn frame_sorter_radl_and_malformed_slot_guards() {
        // Verify FlushBeforePush flushes prior GOP frames while letting RADL pictures
        // (negative POC relative to IRAP) sort before the IRAP.
        let mut sorter = FrameSorter::<i32>::default();
        let make_meta = |poc: i32, flush_behavior: FrameFlushBehavior| DecodeResultMetadata {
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
            output_frame: true,
        };

        let mut emitted = Vec::new();
        for (poc, fb) in [
            (0, FrameFlushBehavior::FlushAndEmitImmediately),
            (2, FrameFlushBehavior::None),
            (1, FrameFlushBehavior::None),
            // New IRAP (IDR_W_RADL) at POC 0, followed by RADL pictures at POC -2, -1, then normal 1.
            (0, FrameFlushBehavior::FlushBeforePush),
            (-2, FrameFlushBehavior::None),
            (-1, FrameFlushBehavior::None),
            (1, FrameFlushBehavior::None),
        ] {
            for f in sorter.put(DecodeResult {
                frame: poc,
                metadata: make_meta(poc, fb),
            }) {
                emitted.push(f.data);
            }
        }
        for f in sorter.flush() {
            emitted.push(f.data);
        }
        assert_eq!(emitted, vec![0, 1, 2, -2, -1, 0, 1]);

        // Malformed RPS slot guards must return typed errors, never panic.
        let mut map = FxHashMap::default();
        map.insert(ReferenceId(1), 2);
        let too_many = [Some(ReferenceId(1)); MAX_REF_PIC_SET_LIST_SIZE + 1];
        assert!(matches!(
            fill_ref_pic_set_slots(&too_many, &map),
            Err(VulkanDecoderError::InvalidInputData(_))
        ));
        assert!(matches!(
            fill_ref_pic_set_slots(&[Some(ReferenceId(99))], &map),
            Err(VulkanDecoderError::NonExistentReferenceRequested)
        ));
        // Tolerant mode missing reference (`None`) maps to 0xFF.
        let tolerant = fill_ref_pic_set_slots(&[Some(ReferenceId(1)), None], &map).unwrap();
        assert_eq!(tolerant[0], 2);
        assert_eq!(tolerant[1], NO_REFERENCE_PICTURE);

        // Missing reference in Strict mode returns CorruptedState cleanly.
        let mut aus = parse_chunked(MAIN8_OPENGOP, 256);
        let mut strict_ctx = ReferenceContextH265::new(CorruptedStateHandling::Strict);
        // Skipping AU 0 (IDR) and feeding AU 1 (TRAIL_R referencing POC 0) must return CorruptedState.
        let err = strict_ctx.put_access_unit(aus.remove(1)).unwrap_err();
        assert!(matches!(err, ReferenceManagementError::CorruptedState));

        // Verify decode_result_metadata maps no_output_of_prior_pics to Discard* behaviors.
        let dummy_meta = DecodePictureMeta {
            coded_extent: vk::Extent2D {
                width: 352,
                height: 288,
            },
            cropped_extent: vk::Extent2D {
                width: 352,
                height: 288,
            },
            crop_offset: vk::Offset2D { x: 0, y: 0 },
            color_space: ColorSpace::BT709,
            color_range: ColorRange::Limited,
            pixel_format: PixelFormat::Nv12,
        };
        let mut irap_info = Box::new(DecodeInformationH265 {
            bitstream: vec![0, 0, 1, 0x28, 0x01],
            slice_segment_offsets: vec![0],
            vps_id: 0,
            sps_id: 0,
            pps_id: 0,
            pic_order_cnt_val: 0,
            is_irap: true,
            is_idr: true,
            is_reference: true,
            short_term_ref_pic_set_sps_flag: false,
            num_bits_for_st_ref_pic_set_in_slice: 0,
            num_delta_pocs_of_ref_rps_idx: 0,
            ref_pic_set_st_curr_before: Vec::new(),
            ref_pic_set_st_curr_after: Vec::new(),
            ref_pic_set_lt_curr: Vec::new(),
            reference_pictures: Vec::new(),
            pts: None,
            max_num_reorder_frames: 2,
            flush_behavior: FrameFlushBehavior::FlushAndEmitImmediately,
            pic_output_flag: false,
            no_output_of_prior_pics: true,
        });
        let result_meta = H265Codec::decode_result_metadata(&irap_info, true, &dummy_meta);
        assert!(!result_meta.output_frame);
        assert_eq!(
            result_meta.flush_behavior,
            FrameFlushBehavior::DiscardAndEmitImmediately
        );

        irap_info.flush_behavior = FrameFlushBehavior::FlushBeforePush;
        let result_meta = H265Codec::decode_result_metadata(&irap_info, true, &dummy_meta);
        assert_eq!(
            result_meta.flush_behavior,
            FrameFlushBehavior::DiscardBeforePush
        );
    }
}
