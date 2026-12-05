use super::ParserErrorH265;

/// HEVC NAL unit type (ITU-T H.265 Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum NalUnitType {
    /// Coded slice segment of a non-TSA, non-STSA trailing picture (non-reference).
    TrailN,
    /// Coded slice segment of a non-TSA, non-STSA trailing picture (reference).
    TrailR,
    /// Coded slice segment of a TSA picture (non-reference).
    TsaN,
    /// Coded slice segment of a TSA picture (reference).
    TsaR,
    /// Coded slice segment of an STSA picture (non-reference).
    StsaN,
    /// Coded slice segment of an STSA picture (reference).
    StsaR,
    /// Coded slice segment of a RADL picture (non-reference).
    RadlN,
    /// Coded slice segment of a RADL picture (reference).
    RadlR,
    /// Coded slice segment of a RASL picture (non-reference).
    RaslN,
    /// Coded slice segment of a RASL picture (reference).
    RaslR,
    /// Reserved non-IRAP SLNR VCL NAL unit types (10, 12, 14).
    RsvVclN(u8),
    /// Reserved non-IRAP sub-layer reference VCL NAL unit types (11, 13, 15).
    RsvVclR(u8),
    /// Coded slice segment of a BLA picture (with leading pictures).
    BlaWLp,
    /// Coded slice segment of a BLA picture (with RADL).
    BlaWRadl,
    /// Coded slice segment of a BLA picture (no leading pictures).
    BlaNLp,
    /// Coded slice segment of an IDR picture (with RADL).
    IdrWRadl,
    /// Coded slice segment of an IDR picture (no leading pictures).
    IdrNLp,
    /// Coded slice segment of a CRA picture.
    CraNut,
    /// Reserved IRAP VCL NAL unit types (22, 23).
    RsvIrapVcl(u8),
    /// Reserved non-IRAP VCL NAL unit types (24..=31).
    RsvVcl(u8),
    /// Video parameter set (32).
    Vps,
    /// Sequence parameter set (33).
    Sps,
    /// Picture parameter set (34).
    Pps,
    /// Access unit delimiter (35).
    Aud,
    /// End of sequence (36).
    Eos,
    /// End of bitstream (37).
    Eob,
    /// Filler data (38).
    Fd,
    /// Prefix supplemental enhancement information (39).
    PrefixSei,
    /// Suffix supplemental enhancement information (40).
    SuffixSei,
    /// Reserved non-VCL NAL unit types (41..=47).
    RsvNvcl(u8),
    /// Unspecified NAL unit types (48..=63).
    Unspec(u8),
}

impl NalUnitType {
    pub(crate) fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::TrailN,
            1 => Self::TrailR,
            2 => Self::TsaN,
            3 => Self::TsaR,
            4 => Self::StsaN,
            5 => Self::StsaR,
            6 => Self::RadlN,
            7 => Self::RadlR,
            8 => Self::RaslN,
            9 => Self::RaslR,
            10 | 12 | 14 => Self::RsvVclN(raw),
            11 | 13 | 15 => Self::RsvVclR(raw),
            16 => Self::BlaWLp,
            17 => Self::BlaWRadl,
            18 => Self::BlaNLp,
            19 => Self::IdrWRadl,
            20 => Self::IdrNLp,
            21 => Self::CraNut,
            22 | 23 => Self::RsvIrapVcl(raw),
            24..=31 => Self::RsvVcl(raw),
            32 => Self::Vps,
            33 => Self::Sps,
            34 => Self::Pps,
            35 => Self::Aud,
            36 => Self::Eos,
            37 => Self::Eob,
            38 => Self::Fd,
            39 => Self::PrefixSei,
            40 => Self::SuffixSei,
            41..=47 => Self::RsvNvcl(raw),
            _ => Self::Unspec(raw),
        }
    }

    pub(crate) fn raw(self) -> u8 {
        match self {
            Self::TrailN => 0,
            Self::TrailR => 1,
            Self::TsaN => 2,
            Self::TsaR => 3,
            Self::StsaN => 4,
            Self::StsaR => 5,
            Self::RadlN => 6,
            Self::RadlR => 7,
            Self::RaslN => 8,
            Self::RaslR => 9,
            Self::RsvVclN(v) => v,
            Self::RsvVclR(v) => v,
            Self::BlaWLp => 16,
            Self::BlaWRadl => 17,
            Self::BlaNLp => 18,
            Self::IdrWRadl => 19,
            Self::IdrNLp => 20,
            Self::CraNut => 21,
            Self::RsvIrapVcl(v) => v,
            Self::RsvVcl(v) => v,
            Self::Vps => 32,
            Self::Sps => 33,
            Self::Pps => 34,
            Self::Aud => 35,
            Self::Eos => 36,
            Self::Eob => 37,
            Self::Fd => 38,
            Self::PrefixSei => 39,
            Self::SuffixSei => 40,
            Self::RsvNvcl(v) => v,
            Self::Unspec(v) => v,
        }
    }

    /// Returns `true` if this is a VCL NAL unit (`nal_unit_type <= 31`).
    #[allow(dead_code)]
    pub(crate) fn is_vcl(self) -> bool {
        self.raw() <= 31
    }

    /// Returns `true` if this is a coded slice segment NAL type recognized in
    /// ITU-T H.265 v1-v8 (TRAIL, TSA, STSA, RADL, RASL, BLA, IDR, CRA).
    pub(crate) fn is_slice_segment(self) -> bool {
        matches!(self.raw(), 0..=9 | 16..=21)
    }

    /// Returns `true` if this is an IRAP picture (`BLA_W_LP..=RSV_IRAP_VCL23`, 16..=23).
    pub(crate) fn is_irap(self) -> bool {
        matches!(self.raw(), 16..=23)
    }

    /// Returns `true` if this is an IDR picture (`IDR_W_RADL` or `IDR_N_LP`).
    pub(crate) fn is_idr(self) -> bool {
        matches!(self, Self::IdrWRadl | Self::IdrNLp)
    }

    /// Returns `true` if this is a BLA picture (`BLA_W_LP`, `BLA_W_RADL`, or `BLA_N_LP`).
    #[allow(dead_code)]
    pub(crate) fn is_bla(self) -> bool {
        matches!(self, Self::BlaWLp | Self::BlaWRadl | Self::BlaNLp)
    }

    /// Returns `true` if this is a CRA picture (`CRA_NUT`).
    #[allow(dead_code)]
    pub(crate) fn is_cra(self) -> bool {
        matches!(self, Self::CraNut)
    }

    /// Returns `true` if this is a RASL picture (`RASL_N` or `RASL_R`).
    pub(crate) fn is_rasl(self) -> bool {
        matches!(self, Self::RaslN | Self::RaslR)
    }

    /// Returns `true` if this is a RADL picture (`RADL_N` or `RADL_R`).
    pub(crate) fn is_radl(self) -> bool {
        matches!(self, Self::RadlN | Self::RadlR)
    }

    /// Returns `true` if this is a sub-layer non-reference (SLNR) picture
    /// (ITU-T H.265 §7.4.2.2: types 0, 2, 4, 6, 8, 10, 12, 14).
    pub(crate) fn is_sub_layer_non_ref(self) -> bool {
        matches!(self.raw(), 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14)
    }

    /// Returns `true` if this non-VCL NAL unit precedes the first VCL NAL unit of
    /// a new access unit per ITU-T H.265 §7.4.2.4.4.
    pub(crate) fn starts_access_unit_before_vcl(self) -> bool {
        matches!(
            self.raw(),
            32 | 33 | 34 | 35 | 39 | 41..=44 | 48..=55
        )
    }
}

/// Two-byte HEVC NAL unit header (ITU-T H.265 §7.3.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NalUnitHeader {
    pub nal_unit_type: NalUnitType,
    pub nuh_layer_id: u8,
    /// `TemporalId = nuh_temporal_id_plus1 - 1` (in `0..=6`).
    pub temporal_id: u8,
}

impl NalUnitHeader {
    pub(crate) const SIZE: usize = 2;

    /// Parses a 2-byte HEVC NAL unit header from the start of a NAL unit (after
    /// any Annex B start code prefix).
    pub(crate) fn parse(nal_bytes: &[u8]) -> Result<Self, ParserErrorH265> {
        if nal_bytes.len() < Self::SIZE {
            return Err(ParserErrorH265::InvalidNalHeader(
                "NAL unit shorter than 2-byte header",
            ));
        }

        let b0 = nal_bytes[0];
        let b1 = nal_bytes[1];

        if (b0 & 0x80) != 0 {
            return Err(ParserErrorH265::InvalidNalHeader(
                "forbidden_zero_bit must be 0",
            ));
        }

        let nal_unit_type = NalUnitType::from_raw((b0 >> 1) & 0x3F);
        let nuh_layer_id = ((b0 & 0x01) << 5) | ((b1 >> 3) & 0x1F);
        let nuh_temporal_id_plus1 = b1 & 0x07;
        if nuh_temporal_id_plus1 == 0 {
            return Err(ParserErrorH265::InvalidNalHeader(
                "nuh_temporal_id_plus1 must not be 0",
            ));
        }

        Ok(Self {
            nal_unit_type,
            nuh_layer_id,
            temporal_id: nuh_temporal_id_plus1 - 1,
        })
    }
}
