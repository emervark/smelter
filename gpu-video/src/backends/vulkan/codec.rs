use std::{collections::VecDeque, num::NonZeroU32, sync::Arc};

use ash::vk;
use rustc_hash::FxHashMap;

use crate::{
    PixelFormat,
    backends::vulkan::VulkanDecoderError,
    backends::vulkan::VulkanEncoderError,
    backends::vulkan::vulkan_decoder::SessionParams,
    backends::vulkan::vulkan_device::caps::{
        NativeDecodeCapabilities, NativeDecodeProfileCapabilities, NativeEncodeCapabilities,
        NativeEncodeProfileCapabilities, NativeEncodeQualityLevelProperties,
    },
    backends::vulkan::vulkan_encoder::FullEncoderParameters,
    backends::vulkan::wrappers::ProfileInfo,
    device::{ColorRange, ColorSpace},
    frame_sorter::DecodeResultMetadata,
    parameters::RateControl,
    parser::reference_manager::ReferenceId,
};

pub(crate) mod h264;
pub(crate) mod h265;

pub(crate) enum ParameterSetUpdate<'a, C: Codec> {
    /// Identical parameter set already stored; no Vulkan update needed.
    Unchanged,
    /// New parameter set key; add to existing `VkVideoSessionParametersKHR`.
    Add(C::VkParameters<'a>),
    /// Existing parameter set key replaced; recreate `VkVideoSessionParametersKHR` using template.
    Replace(C::VkParameters<'a>),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DecodePictureMeta {
    pub(crate) coded_extent: vk::Extent2D,
    pub(crate) cropped_extent: vk::Extent2D,
    pub(crate) crop_offset: vk::Offset2D,
    pub(crate) color_space: ColorSpace,
    pub(crate) color_range: ColorRange,
    pub(crate) pixel_format: PixelFormat,
}

pub(crate) trait DecodeCodec: Codec + 'static {
    type DecodeProfileKey: Clone + Copy + PartialEq + Eq + std::fmt::Debug + Send;
    type ParameterSetStore: Default + Send;
    type ParameterSet;
    type DecodeInfo;

    type StdReferenceInfo: Copy;
    type DpbSlotInfo<'a>: vk::ExtendsVideoReferenceSlotInfoKHR;

    type PictureInfoData;
    type PictureInfo<'a>: vk::ExtendsVideoDecodeInfoKHR;

    fn has_any_decode_profile(caps: &Self::NativeDecodeCodecCapabilities) -> bool;

    fn decode_profile_capabilities<'a>(
        caps: &'a Self::NativeDecodeCodecCapabilities,
        profile_key: &Self::DecodeProfileKey,
    ) -> Option<&'a NativeDecodeProfileCapabilities<Self>>;

    fn max_level_idc(
        caps: &Self::CodecSpecificDecodeCapabilities<'_>,
    ) -> Result<u8, VulkanDecoderError>;

    fn is_profile_compatible(
        current: &Self::DecodeProfileKey,
        new: &Self::DecodeProfileKey,
    ) -> bool;

    fn can_share_session(current: &Self::DecodeProfileKey, new: &Self::DecodeProfileKey) -> bool;

    fn combine_profile<'a>(
        current_key: Self::DecodeProfileKey,
        current_info: Arc<ProfileInfo<'a>>,
        new_key: Self::DecodeProfileKey,
        new_info: Arc<ProfileInfo<'a>>,
    ) -> (Self::DecodeProfileKey, Arc<ProfileInfo<'a>>);

    fn requires_existing_session(param: &Self::ParameterSet) -> bool;

    fn session_params_from_parameter_set<'a>(
        param: &Self::ParameterSet,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<Option<SessionParams<'a, Self>>, VulkanDecoderError>;

    fn session_params_for_picture<'a>(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<SessionParams<'a, Self>, VulkanDecoderError>;

    fn insert_parameter_set<'a>(
        store: &'a mut Self::ParameterSetStore,
        param: Self::ParameterSet,
    ) -> Result<ParameterSetUpdate<'a, Self>, VulkanDecoderError>;

    fn all_vk_parameters<'a>(
        store: &'a Self::ParameterSetStore,
        profile_key: &Self::DecodeProfileKey,
    ) -> Self::VkParameters<'a>;

    fn active_picture_meta(
        store: &Self::ParameterSetStore,
        decode_info: &Self::DecodeInfo,
    ) -> Result<DecodePictureMeta, VulkanDecoderError>;

    fn bitstream_bytes(decode_info: &Self::DecodeInfo) -> &[u8];

    /// Whether the decoded picture's DPB slot stays active in the decoder's `slot_active_bitmap`
    /// after submission (until a subsequent `Drop` or session reset).
    fn retains_reference_slot(decode_info: &Self::DecodeInfo) -> bool;

    fn setup_reference_info(decode_info: &Self::DecodeInfo) -> Self::StdReferenceInfo;

    fn dpb_slot_info<'a>(ref_info: &'a Self::StdReferenceInfo) -> Self::DpbSlotInfo<'a>;

    fn reference_pictures(
        decode_info: &Self::DecodeInfo,
    ) -> Vec<(ReferenceId, Self::StdReferenceInfo)>;

    fn picture_info_data(
        decode_info: &Self::DecodeInfo,
        is_reset: bool,
        reference_id_to_dpb_slot: &FxHashMap<ReferenceId, usize>,
    ) -> Result<Self::PictureInfoData, VulkanDecoderError>;

    fn picture_info<'a>(data: &'a Self::PictureInfoData) -> Self::PictureInfo<'a>;

    fn decode_result_metadata(
        decode_info: &Self::DecodeInfo,
        is_reset: bool,
        picture_meta: &DecodePictureMeta,
    ) -> DecodeResultMetadata;
}

pub(crate) trait EncodeCodec: Codec {
    fn profile_info<'a>(params: &FullEncoderParameters<Self>) -> ProfileInfo<'a>;
    fn encode_profile_capabilities(
        caps: &Self::NativeEncodeCodecCapabilities,
        profile: Self::Profile,
    ) -> Option<&NativeEncodeProfileCapabilities<Self>>;
    fn encode_codec_profile_capabilities(
        caps: &NativeEncodeCapabilities,
        profile: Self::Profile,
    ) -> Result<&NativeEncodeProfileCapabilities<Self>, VulkanEncoderError> {
        let codec_caps = Self::encode_codec_capabilities(caps)
            .ok_or(VulkanEncoderError::VulkanEncoderUnsupported)?;
        Self::encode_profile_capabilities(codec_caps, profile)
            .ok_or_else(|| VulkanEncoderError::ProfileUnsupported(format!("{profile:?}")))
    }
    fn codec_parameters(
        parameters: &FullEncoderParameters<Self>,
        codec_capabilities: &Self::CodecSpecificEncodeCapabilities<'_>,
    ) -> Result<Self::OwnedParameters, VulkanEncoderError>;
    fn vk_parameters<'a>(parameters: &'a Self::OwnedParameters) -> Self::VkParameters<'a>;

    type BitstreamUnitData;
    fn bitstream_unit_data(
        codec_capabilities: &Self::CodecSpecificEncodeCapabilities<'_>,
        is_idr: bool,
    ) -> Self::BitstreamUnitData;
    type BitstreamUnitInfo<'a>;
    fn bitstream_unit_info<'a>(
        data: &'a Self::BitstreamUnitData,
        rate_control: RateControl,
        capabilities: &NativeEncodeQualityLevelProperties<Self>,
        is_idr: bool,
    ) -> Self::BitstreamUnitInfo<'a>;

    type ReferenceInfo: Copy + Send + 'static;
    type ReferenceListInfo;
    fn reference_list_info(
        counters: &Self::EncodingCounters,
        active_reference_slots: &VecDeque<(usize, Self::ReferenceInfo)>,
    ) -> Self::ReferenceListInfo;
    fn new_slot_reference_info(
        counters: &Self::EncodingCounters,
        is_idr: bool,
    ) -> Self::ReferenceInfo;

    type PictureInfoData;
    fn picture_info_data(
        counters: &Self::EncodingCounters,
        codec_capabilities: &Self::CodecSpecificEncodeCapabilities<'_>,
        is_idr: bool,
        ref_lists: &Self::ReferenceListInfo,
    ) -> Self::PictureInfoData;
    type PictureInfo<'a>: vk::ExtendsVideoEncodeInfoKHR;
    fn picture_info<'a, 'b: 'a>(
        data: &'a Self::PictureInfoData,
        bitstream_unit_infos: &'a [Self::BitstreamUnitInfo<'b>],
    ) -> Self::PictureInfo<'a>;

    type DpbSlotInfo<'a>: vk::ExtendsVideoReferenceSlotInfoKHR;
    fn dpb_slot_info<'a>(reference_info: &'a Self::ReferenceInfo) -> Self::DpbSlotInfo<'a>;
    fn new_slot_dpb_slot_info<'a>(
        reference_info: &'a Self::ReferenceInfo,
    ) -> Self::DpbSlotInfo<'a> {
        Self::dpb_slot_info(reference_info)
    }

    type EncodingCounters: Default + Clone + Copy + Send;
    fn advance_counters(counters: &mut Self::EncodingCounters, is_idr: bool);
    fn counters_idr(counters: &mut Self::EncodingCounters);

    type CodecRateControlLayerInfo<'a>: vk::ExtendsVideoEncodeRateControlLayerInfoKHR;
    type CodecRateControlInfo<'a>: vk::ExtendsVideoBeginCodingInfoKHR
        + vk::ExtendsVideoCodingControlInfoKHR;
    fn codec_rate_control_layer_info<'a>(
        rate_control: RateControl,
    ) -> Option<Vec<Self::CodecRateControlLayerInfo<'a>>>;
    fn codec_rate_control_info<'a>(
        layers: Option<&'a [vk::VideoEncodeRateControlLayerInfoKHR<'a>]>,
        idr_period: u32,
    ) -> Option<Self::CodecRateControlInfo<'a>>;

    type CodecWriteParametersInfo: Copy;
    type CodecEncodeSessionParametersGetInfo<'a>: vk::ExtendsVideoEncodeSessionParametersGetInfoKHR;
    fn codec_session_parameters_get_info<'a>(
        info: Self::CodecWriteParametersInfo,
    ) -> Self::CodecEncodeSessionParametersGetInfo<'a>;
    fn codec_write_parameters_info_all() -> Self::CodecWriteParametersInfo;

    fn resolve_idr_period<'a>(
        quality_level_properties: &Self::CodecSpecificEncodeQualityLevelProperties<'a>,
        user_provided: Option<NonZeroU32>,
    ) -> NonZeroU32;

    fn resolve_max_references<'a>(
        quality_level_properties: &Self::CodecSpecificEncodeQualityLevelProperties<'a>,
        codec_capabilities: &Self::CodecSpecificEncodeCapabilities<'a>,
        user_provided: Option<NonZeroU32>,
    ) -> NonZeroU32;
}

pub(crate) trait Codec: CodecCapabilities + std::fmt::Debug + Clone {
    type Profile: Copy + std::fmt::Debug + Send;

    // Parameters
    type OwnedParameters;
    type VkParameters<'a>;

    type VideoDecodeSessionParametersAddInfo<'a>: vk::ExtendsVideoSessionParametersUpdateInfoKHR;
    type VideoDecodeSessionParametersCreateInfo<'a>: vk::ExtendsVideoSessionParametersCreateInfoKHR;

    type VideoEncodeSessionParametersAddInfo<'a>;
    type VideoEncodeSessionParametersCreateInfo<'a>: vk::ExtendsVideoSessionParametersCreateInfoKHR;

    fn decode_parameters_add_info<'a: 'b, 'b>(
        parameters: &'b Self::VkParameters<'a>,
    ) -> Self::VideoDecodeSessionParametersAddInfo<'b>;
    fn decode_parameters_create_info<'a: 'b, 'b>(
        add_info: &'b Self::VideoDecodeSessionParametersAddInfo<'a>,
    ) -> Self::VideoDecodeSessionParametersCreateInfo<'b>;

    fn encode_parameters_add_info<'a: 'b, 'b>(
        parameters: &'b Self::VkParameters<'a>,
    ) -> Self::VideoEncodeSessionParametersAddInfo<'b>;
    fn encode_parameters_create_info<'a: 'b, 'b>(
        add_info: &'b Self::VideoEncodeSessionParametersAddInfo<'a>,
    ) -> Self::VideoEncodeSessionParametersCreateInfo<'b>;
}

pub(crate) trait CodecCapabilities: std::fmt::Debug + Clone {
    type CodecSpecificDecodeCapabilities<'a>: CodecSpecificDecodeCapabilities;
    type CodecSpecificEncodeCapabilities<'a>: CodecSpecificEncodeCapabilities;
    type CodecSpecificEncodeQualityLevelProperties<'a>: CodecSpecificEncoderQualityLevelProperties;
    type NativeDecodeCodecCapabilities: Clone;
    type NativeEncodeCodecCapabilities;

    fn static_decode_capabilities<'a>(
        codec_caps: &Self::CodecSpecificDecodeCapabilities<'a>,
    ) -> Self::CodecSpecificDecodeCapabilities<'static>;
    fn static_encode_capabilities<'a>(
        codec_caps: &Self::CodecSpecificEncodeCapabilities<'a>,
    ) -> Self::CodecSpecificEncodeCapabilities<'static>;
    fn static_encode_qlp<'a>(
        codec_qlp: &Self::CodecSpecificEncodeQualityLevelProperties<'a>,
    ) -> Self::CodecSpecificEncodeQualityLevelProperties<'static>;
    fn decode_codec_capabilities(
        capabilities: &NativeDecodeCapabilities,
    ) -> Option<&Self::NativeDecodeCodecCapabilities>;
    fn encode_codec_capabilities(
        capabilities: &NativeEncodeCapabilities,
    ) -> Option<&Self::NativeEncodeCodecCapabilities>;
}

pub(crate) trait CodecSpecificDecodeCapabilities:
    std::fmt::Debug + Clone + Default + vk::ExtendsVideoCapabilitiesKHR
{
}

pub(crate) trait CodecSpecificEncodeCapabilities:
    std::fmt::Debug + Clone + Default + vk::ExtendsVideoCapabilitiesKHR
{
}

pub(crate) trait CodecSpecificEncoderQualityLevelProperties:
    std::fmt::Debug + Clone + Default + vk::ExtendsVideoEncodeQualityLevelPropertiesKHR
{
    fn zeroed(&self) -> bool;
}
