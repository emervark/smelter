pub use crate::adapter::{DeviceType, VideoAdapterInfo};

use crate::parameters::{ProfileH264, ProfileH265};

/// The device capabilities for encoding
#[derive(Debug, Clone, Copy)]
pub struct EncodeCapabilities {
    pub h264: Option<EncodeH264Capabilities>,
    pub h265: Option<EncodeH265Capabilities>,
}

/// The device capabilities for H265 encoding.
///
/// See [`ProfileH265`] for information about what profiles are.
#[derive(Debug, Clone, Copy)]
pub struct EncodeH265Capabilities {
    pub main_profile: Option<EncodeProfileCapabilities>,
}

impl EncodeH265Capabilities {
    pub fn max_profile(&self) -> Option<ProfileH265> {
        if self.main_profile.is_some() {
            Some(ProfileH265::Main)
        } else {
            None
        }
    }
}

/// The device capabilities for H264 encoding.
///
/// See [`ProfileH264`] for information about what profiles are.
#[derive(Debug, Clone, Copy)]
pub struct EncodeH264Capabilities {
    pub baseline_profile: Option<EncodeProfileCapabilities>,
    pub main_profile: Option<EncodeProfileCapabilities>,
    pub high_profile: Option<EncodeProfileCapabilities>,
}

impl EncodeH264Capabilities {
    pub fn max_profile(&self) -> Option<ProfileH264> {
        if self.high_profile.is_some() {
            Some(ProfileH264::High)
        } else if self.main_profile.is_some() {
            Some(ProfileH264::Main)
        } else if self.baseline_profile.is_some() {
            Some(ProfileH264::Baseline)
        } else {
            None
        }
    }
}

/// Rate control capabilities supported by the encode profile
#[derive(Debug, Clone, Copy)]
pub struct RateControlCapabilities {
    pub vbr_supported: bool,
    pub cbr_supported: bool,
}

/// The device capabilities for encoding in a specific codec, at a specific profile
#[derive(Debug, Clone, Copy)]
pub struct EncodeProfileCapabilities {
    /// The minimum width of the coded image
    pub min_width: u32,
    /// The maximum width of the coded image
    pub max_width: u32,
    /// The minimum height of the coded image
    pub min_height: u32,
    /// The maximum height of the coded image
    pub max_height: u32,
    // The supported rate control modes
    pub rate_control: RateControlCapabilities,
    /// Maximum number of back references a P-frame can have
    pub max_references: u32,
}

/// The device capabilities for decoding
#[derive(Debug, Clone, Copy)]
pub struct DecodeCapabilities {
    pub h264: Option<DecodeH264Capabilities>,
    pub h265: Option<DecodeH265Capabilities>,
}

#[cfg(feature = "wgpu")]
impl DecodeCapabilities {
    /// Filters decode capabilities to what can be output through the wgpu texture path
    /// given the wgpu adapter/device feature support.
    pub(crate) fn restrict_to_wgpu_features(&mut self, supports_16bit_norm: bool) {
        if !supports_16bit_norm && let Some(h265) = &mut self.h265 {
            h265.main10_profile = None;
            if h265.main_profile.is_none() {
                self.h265 = None;
            }
        }
    }
}

/// The device capabilities for H265 decoding.
///
/// See [`ProfileH265`] for information about what profiles are.
#[derive(Debug, Clone, Copy)]
pub struct DecodeH265Capabilities {
    pub main_profile: Option<DecodeH265ProfileCapabilities>,
    pub main10_profile: Option<DecodeH265ProfileCapabilities>,
}

/// The device capabilities for H265 decoding in a specific profile
#[derive(Debug, Clone, Copy)]
pub struct DecodeH265ProfileCapabilities {
    /// The minimum width of the coded image
    pub min_width: u32,
    /// The maximum width of the coded image
    pub max_width: u32,
    /// The minimum height of the coded image
    pub min_height: u32,
    /// The maximum height of the coded image
    pub max_height: u32,
    /// The maximum H265 level
    pub max_level_idc: u8,
}

/// The device capabilities for H264 decoding.
///
/// See [`ProfileH264`] for information about what profiles are.
#[derive(Debug, Clone, Copy)]
pub struct DecodeH264Capabilities {
    pub baseline_profile: Option<DecodeH264ProfileCapabilities>,
    pub main_profile: Option<DecodeH264ProfileCapabilities>,
    pub high_profile: Option<DecodeH264ProfileCapabilities>,
}

/// The device capabilities for H264 decoding in a specific profile
#[derive(Debug, Clone, Copy)]
pub struct DecodeH264ProfileCapabilities {
    /// The minimum width of the coded image
    pub min_width: u32,
    /// The maximum width of the coded image
    pub max_width: u32,
    /// The minimum height of the coded image
    pub min_height: u32,
    /// The maximum height of the coded image
    pub max_height: u32,
    /// The maximum H264 level
    pub max_level_idc: u8,
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;

    fn dummy_h265_profile(max_width: u32) -> DecodeH265ProfileCapabilities {
        DecodeH265ProfileCapabilities {
            min_width: 64,
            max_width,
            min_height: 64,
            max_height: 4320,
            max_level_idc: 153,
        }
    }

    #[test]
    fn wgpu_feature_filter_controls_main10_availability() {
        let base = DecodeCapabilities {
            h264: None,
            h265: Some(DecodeH265Capabilities {
                main_profile: Some(dummy_h265_profile(8192)),
                main10_profile: Some(dummy_h265_profile(4096)),
            }),
        };

        // With TEXTURE_FORMAT_16BIT_NORM: both Main and Main10 remain available.
        let mut with_feature = base;
        with_feature.restrict_to_wgpu_features(true);
        let h265 = with_feature.h265.unwrap();
        assert!(h265.main_profile.is_some());
        assert_eq!(h265.main10_profile.unwrap().max_width, 4096);

        // Without TEXTURE_FORMAT_16BIT_NORM: Main stays available, Main10 is cleared.
        let mut without_feature = base;
        without_feature.restrict_to_wgpu_features(false);
        let h265 = without_feature.h265.unwrap();
        assert_eq!(h265.main_profile.unwrap().max_width, 8192);
        assert!(h265.main10_profile.is_none());

        // Main10-only H.265 without TEXTURE_FORMAT_16BIT_NORM clears `h265` to None.
        let mut main10_only = DecodeCapabilities {
            h264: None,
            h265: Some(DecodeH265Capabilities {
                main_profile: None,
                main10_profile: Some(dummy_h265_profile(4096)),
            }),
        };
        main10_only.restrict_to_wgpu_features(false);
        assert!(main10_only.h265.is_none());
    }
}
