use thiserror::Error;

use super::nalu_splitter::NALUSplitter;

pub(crate) mod au_splitter;
pub(crate) mod bitstream;
pub(crate) mod common;
pub(crate) mod nalu;
pub(crate) mod poc_rps;
pub(crate) mod pps;
pub(crate) mod slice;
pub(crate) mod sps;
pub(crate) mod vps;

#[cfg(test)]
mod tests;

use au_splitter::{AccessUnitH265, AuSplitterH265, NalParserH265};
use bitstream::BitstreamError;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum ParserErrorH265 {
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

/// Streaming Annex B HEVC parser producing [`AccessUnitH265`]s.
///
/// Reuses the crate's codec-generic Annex B NAL unit splitter and mirrors the
/// structure of [`super::h264::ParserH264`].
#[derive(Default)]
pub(crate) struct ParserH265 {
    nalu_splitter: NALUSplitter,
    nal_parser: NalParserH265,
    au_splitter: AuSplitterH265,
}

impl ParserH265 {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feeds an Annex B byte chunk into the parser and returns any completed
    /// access units.
    pub(crate) fn parse(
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
    pub(crate) fn flush(&mut self) -> Result<Vec<AccessUnitH265>, ParserErrorH265> {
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

    pub(crate) fn nal_parser(&self) -> &NalParserH265 {
        &self.nal_parser
    }
}
