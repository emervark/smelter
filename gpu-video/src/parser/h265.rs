#![cfg_attr(not(vulkan), allow(dead_code))]

use thiserror::Error;

use super::h264::AvccPrefixLength;
use super::nalu_splitter::NALUSplitter;

pub(crate) mod au_splitter;
pub(crate) mod bitstream;
pub(crate) mod common;
pub(crate) mod nalu;
#[cfg(any(vulkan, test))]
pub(crate) mod poc_rps;
pub(crate) mod pps;
#[cfg(vulkan)]
pub(crate) mod reference_manager;
pub(crate) mod slice;
pub(crate) mod sps;
pub(crate) mod vps;

#[cfg(test)]
mod tests;

pub use au_splitter::AccessUnitH265;
use au_splitter::{AuSplitterH265, NalParserH265};
pub use bitstream::BitstreamError;

/// Byte length of the NAL unit length prefix in HVCC streams.
pub type HvccPrefixLength = AvccPrefixLength;

/// Format of the H.265 (HEVC) bytestream fed to the parser.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputBytestreamFormatH265 {
    /// NAL units are separated by start codes (`0x000001` or `0x00000001`).
    #[default]
    AnnexB,

    /// Each NAL unit is prefixed with its length as a 1, 2 or 4-byte big-endian integer.
    ///
    /// The prefix length is stored in the `lengthSizeMinusOne` field of the
    /// `HEVCDecoderConfigurationRecord` (the `hvcC` box in MP4 / `CodecPrivate` in Matroska).
    /// In practice the prefix is almost always 4 bytes long.
    Hvcc { prefix_length: HvccPrefixLength },
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserOptionsH265 {
    pub input_format: InputBytestreamFormatH265,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParserErrorH265 {
    #[error("HEVC bitstream error: {0}")]
    Bitstream(#[from] BitstreamError),

    #[error("invalid HEVC NAL unit header: {0}")]
    InvalidNalHeader(&'static str),

    #[error("HEVC syntax element `{field}` value {value} out of range [{min}, {max}]")]
    OutOfRange {
        field: &'static str,
        value: i64,
        min: i64,
        max: i64,
    },

    #[error("invalid HEVC short-term reference picture set: {0}")]
    InvalidShortTermRps(&'static str),

    #[error("invalid HEVC SPS: {0}")]
    InvalidSps(&'static str),

    #[error("invalid HEVC slice segment header: {0}")]
    InvalidSliceHeader(&'static str),

    #[error("slice references unknown PPS id {0}")]
    UnknownPps(u8),

    #[error("PPS references unknown SPS id {0}")]
    UnknownSps(u8),
}

/// Streaming Annex B / HVCC HEVC parser producing [`AccessUnitH265`]s.
///
/// Reuses the crate's codec-generic NAL unit splitter and mirrors the
/// structure of [`super::h264::ParserH264`].
#[derive(Default)]
pub struct ParserH265 {
    nalu_splitter: NALUSplitter,
    nal_parser: NalParserH265,
    au_splitter: AuSplitterH265,
}

impl ParserH265 {
    pub fn new(options: ParserOptionsH265) -> Self {
        Self {
            nalu_splitter: NALUSplitter::new_h265(options.input_format),
            ..Self::default()
        }
    }

    pub fn with_options(options: ParserOptionsH265) -> Self {
        Self::new(options)
    }

    /// Feeds a byte chunk in the configured input format into the parser and
    /// returns any completed access units.
    pub fn parse(
        &mut self,
        bytes: &[u8],
        pts: Option<u64>,
    ) -> Result<Vec<AccessUnitH265>, ParserErrorH265> {
        let nalus = self.nalu_splitter.push(bytes, pts);
        let mut access_units = Vec::new();

        for (nalu_bytes, nalu_pts) in nalus {
            let nalu = self.nal_parser.parse_nalu(nalu_bytes, nalu_pts)?;
            if let Some(au) = self.au_splitter.put_nalu(nalu) {
                access_units.push(au);
            }
        }

        Ok(access_units)
    }

    /// Flushes any buffered NAL units and final access unit at end-of-stream.
    pub fn flush(&mut self) -> Result<Vec<AccessUnitH265>, ParserErrorH265> {
        let nalus = self.nalu_splitter.flush();
        let mut access_units = Vec::new();

        for (nalu_bytes, nalu_pts) in nalus {
            let nalu = self.nal_parser.parse_nalu(nalu_bytes, nalu_pts)?;
            if let Some(au) = self.au_splitter.put_nalu(nalu) {
                access_units.push(au);
            }
        }

        if let Some(au) = self.au_splitter.flush() {
            access_units.push(au);
        }

        Ok(access_units)
    }

    #[cfg(test)]
    pub(crate) fn nal_parser(&self) -> &NalParserH265 {
        &self.nal_parser
    }
}
