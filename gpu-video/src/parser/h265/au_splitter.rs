use std::sync::Arc;

use super::{
    ParserErrorH265,
    bitstream::{MAX_SLICE_HEADER_RBSP_BYTES, extract_rbsp, extract_rbsp_prefix},
    nalu::{NalUnitHeader, NalUnitType},
    pps::Pps,
    slice::{SliceSegment, SliceSegmentHeader},
    sps::Sps,
    vps::Vps,
};

/// Decoded payload of a single HEVC NAL unit.
#[derive(Debug)]
pub(crate) enum ParsedNaluH265 {
    Vps(Arc<Vps>),
    Sps(Arc<Sps>),
    Pps(Arc<Pps>),
    Slice(Box<SliceSegment>),
    Other(NalUnitType),
}

/// HEVC Network Abstraction Layer unit with parsed metadata and raw Annex B bytes.
#[derive(Debug)]
pub(crate) struct NaluH265 {
    pub header: NalUnitHeader,
    pub parsed: ParsedNaluH265,
    /// Raw NAL unit bytes prefixed with the 4-byte Annex B start code (`0x00000001`),
    /// with emulation-prevention bytes intact (matching the format Vulkan Video expects).
    pub raw_bytes: Box<[u8]>,
    pub pts: Option<u64>,
}

/// Group of [`NaluH265`]s constituting one HEVC access unit (coded picture)
/// per ITU-T H.265 §7.4.2.4.4.
#[derive(Debug)]
pub struct AccessUnitH265 {
    pub(crate) nalus: Box<[NaluH265]>,
}

impl AccessUnitH265 {
    /// Returns the first slice segment of this access unit, if present.
    pub(crate) fn first_slice(&self) -> Option<&SliceSegment> {
        self.nalus.iter().find_map(|nalu| match &nalu.parsed {
            ParsedNaluH265::Slice(slice) => Some(slice.as_ref()),
            _ => None,
        })
    }

    /// Iterates over all slice segments in this access unit along with their
    /// Annex B start-code-prefixed raw NAL bytes and PTS.
    pub(crate) fn slices(&self) -> impl Iterator<Item = (&SliceSegment, &[u8], Option<u64>)> {
        self.nalus.iter().filter_map(|nalu| match &nalu.parsed {
            ParsedNaluH265::Slice(slice) => {
                Some((slice.as_ref(), nalu.raw_bytes.as_ref(), nalu.pts))
            }
            _ => None,
        })
    }

    /// Concatenates all slice segment NAL units (each prefixed with `0x00000001`
    /// and with emulation-prevention bytes intact) and returns `(bitstream, slice_segment_offsets)`.
    #[cfg(test)]
    pub(crate) fn slice_bitstream_and_offsets(&self) -> (Vec<u8>, Vec<u32>) {
        let total_len: usize = self
            .nalus
            .iter()
            .filter(|n| matches!(n.parsed, ParsedNaluH265::Slice(_)))
            .map(|n| n.raw_bytes.len())
            .sum();

        let mut bitstream = Vec::with_capacity(total_len);
        let mut offsets = Vec::new();

        for nalu in &self.nalus {
            if matches!(nalu.parsed, ParsedNaluH265::Slice(_)) && !nalu.raw_bytes.is_empty() {
                offsets.push(bitstream.len() as u32);
                bitstream.extend_from_slice(&nalu.raw_bytes);
            }
        }

        (bitstream, offsets)
    }

    /// Returns `true` if this access unit contains an `EOS_NUT` or `EOB_NUT` NAL unit.
    #[cfg(test)]
    pub(crate) fn has_eos(&self) -> bool {
        self.nalus
            .iter()
            .any(|n| matches!(n.header.nal_unit_type, NalUnitType::Eos | NalUnitType::Eob))
    }
}

/// Stateful HEVC NAL unit parser maintaining active VPS, SPS, and PPS tables.
#[derive(Debug)]
pub(crate) struct NalParserH265 {
    #[cfg(test)]
    vps: [Option<Arc<Vps>>; 16],
    sps: [Option<Arc<Sps>>; 16],
    pps: [Option<Arc<Pps>>; 64],
}

impl Default for NalParserH265 {
    fn default() -> Self {
        Self {
            #[cfg(test)]
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
        }
    }
}

impl NalParserH265 {
    #[cfg(test)]
    pub(crate) fn get_vps(&self, id: u8) -> Option<&Arc<Vps>> {
        self.vps.get(usize::from(id)).and_then(Option::as_ref)
    }

    #[cfg(test)]
    pub(crate) fn get_sps(&self, id: u8) -> Option<&Arc<Sps>> {
        self.sps.get(usize::from(id)).and_then(Option::as_ref)
    }

    #[cfg(test)]
    pub(crate) fn get_pps(&self, id: u8) -> Option<&Arc<Pps>> {
        self.pps.get(usize::from(id)).and_then(Option::as_ref)
    }

    /// Parses one Annex B NAL unit (as emitted by `NALUSplitter`, starting with
    /// a `0x00000001` or `0x000001` start code, or raw NAL bytes without start code).
    pub(crate) fn parse_nalu(
        &mut self,
        nalu_bytes: Vec<u8>,
        pts: Option<u64>,
    ) -> Result<NaluH265, ParserErrorH265> {
        let nal_body = strip_annexb_start_code(&nalu_bytes);
        let header = NalUnitHeader::parse(nal_body)?;
        let payload = &nal_body[NalUnitHeader::SIZE..];

        // Per ITU-T H.265 §7.4.2.2, base-layer (Annex A) decoders ignore NAL units with
        // `nuh_layer_id != 0`.
        let parsed = if header.nuh_layer_id != 0 {
            ParsedNaluH265::Other(header.nal_unit_type)
        } else {
            match header.nal_unit_type {
                NalUnitType::Vps => {
                    let rbsp = extract_rbsp(payload);
                    let vps = Arc::new(Vps::parse(&rbsp)?);
                    #[cfg(test)]
                    {
                        self.vps[usize::from(vps.vps_video_parameter_set_id)] =
                            Some(Arc::clone(&vps));
                    }
                    ParsedNaluH265::Vps(vps)
                }
                NalUnitType::Sps => {
                    let rbsp = extract_rbsp(payload);
                    let sps = Arc::new(Sps::parse(&rbsp)?);
                    self.sps[usize::from(sps.sps_seq_parameter_set_id)] = Some(Arc::clone(&sps));
                    ParsedNaluH265::Sps(sps)
                }
                NalUnitType::Pps => {
                    let rbsp = extract_rbsp(payload);
                    let pps = Arc::new(Pps::parse(&rbsp)?);
                    self.pps[usize::from(pps.pps_pic_parameter_set_id)] = Some(Arc::clone(&pps));
                    ParsedNaluH265::Pps(pps)
                }
                t if t.is_slice_segment() => {
                    let rbsp = extract_rbsp_prefix(payload, MAX_SLICE_HEADER_RBSP_BYTES);
                    let (slice_header, pps, sps) = SliceSegmentHeader::parse(
                        header,
                        &rbsp,
                        |id| self.pps[usize::from(id)].clone(),
                        |id| self.sps[usize::from(id)].clone(),
                    )?;
                    ParsedNaluH265::Slice(Box::new(SliceSegment {
                        nal_header: header,
                        header: slice_header,
                        sps,
                        pps,
                    }))
                }
                other => ParsedNaluH265::Other(other),
            }
        };

        Ok(NaluH265 {
            header,
            parsed,
            raw_bytes: nalu_bytes.into_boxed_slice(),
            pts,
        })
    }
}

/// HEVC access unit splitter (ITU-T H.265 §7.4.2.4.4).
///
/// A new access unit starts after at least one VCL NAL unit has been buffered
/// for the current picture when either:
/// - a VCL NAL unit with `first_slice_segment_in_pic_flag == 1` arrives, or
/// - a prefix non-VCL NAL unit arrives (AUD, VPS, SPS, PPS, prefix SEI,
///   `RSV_NVCL41..=44`, or `UNSPEC48..=55`).
///
/// Trailing non-VCL NAL units (suffix SEI, filler data, EOS, EOB,
/// `RSV_NVCL45..=47`, `UNSPEC56..=63`) stay attached to the current access unit.
#[derive(Debug, Default)]
pub(crate) struct AuSplitterH265 {
    buffered_nalus: Vec<NaluH265>,
    has_vcl: bool,
}

impl AuSplitterH265 {
    pub(crate) fn put_nalu(&mut self, nalu: NaluH265) -> Option<AccessUnitH265> {
        let starts_new_au = self.has_vcl
            && match &nalu.parsed {
                ParsedNaluH265::Slice(slice) => slice.header.first_slice_segment_in_pic_flag,
                _ => {
                    nalu.header.nuh_layer_id == 0
                        && nalu.header.nal_unit_type.starts_access_unit_before_vcl()
                }
            };

        let emitted = if starts_new_au {
            self.has_vcl = false;
            Some(AccessUnitH265 {
                nalus: std::mem::take(&mut self.buffered_nalus).into_boxed_slice(),
            })
        } else {
            None
        };

        if matches!(nalu.parsed, ParsedNaluH265::Slice(_)) {
            self.has_vcl = true;
        }
        self.buffered_nalus.push(nalu);

        emitted
    }

    pub(crate) fn flush(&mut self) -> Option<AccessUnitH265> {
        if self.has_vcl {
            self.has_vcl = false;
            Some(AccessUnitH265 {
                nalus: std::mem::take(&mut self.buffered_nalus).into_boxed_slice(),
            })
        } else {
            self.buffered_nalus.clear();
            None
        }
    }
}

fn strip_annexb_start_code(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(&[0, 0, 0, 1]) {
        &bytes[4..]
    } else if bytes.starts_with(&[0, 0, 1]) {
        &bytes[3..]
    } else {
        bytes
    }
}
