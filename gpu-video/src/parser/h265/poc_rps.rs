use super::{
    ParserErrorH265,
    nalu::{NalUnitHeader, NalUnitType},
    slice::{SliceSegment, SliceSegmentHeader},
    sps::Sps,
};

/// High-level HEVC picture classification derived from `nal_unit_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PictureKind {
    /// Instantaneous Decoding Refresh (`IDR_W_RADL` or `IDR_N_LP`).
    Idr,
    /// Broken Link Access (`BLA_W_LP`, `BLA_W_RADL`, or `BLA_N_LP`).
    Bla,
    /// Clean Random Access (`CRA_NUT`).
    Cra,
    /// Reserved IRAP picture (`RSV_IRAP_VCL22` or `RSV_IRAP_VCL23`).
    ReservedIrap,
    /// Random Access Skipped Leading picture (`RASL_N` or `RASL_R`).
    Rasl,
    /// Random Access Decodable Leading picture (`RADL_N` or `RADL_R`).
    Radl,
    /// Regular non-IRAP, non-leading VCL picture (TRAIL, TSA, STSA, etc.).
    Normal,
}

impl PictureKind {
    pub(crate) fn from_nal_unit_type(nal_unit_type: NalUnitType) -> Self {
        match nal_unit_type {
            NalUnitType::IdrWRadl | NalUnitType::IdrNLp => Self::Idr,
            NalUnitType::BlaWLp | NalUnitType::BlaWRadl | NalUnitType::BlaNLp => Self::Bla,
            NalUnitType::CraNut => Self::Cra,
            NalUnitType::RsvIrapVcl(_) => Self::ReservedIrap,
            NalUnitType::RaslN | NalUnitType::RaslR => Self::Rasl,
            NalUnitType::RadlN | NalUnitType::RadlR => Self::Radl,
            _ => Self::Normal,
        }
    }

    #[inline]
    pub(crate) fn is_irap(self) -> bool {
        matches!(self, Self::Idr | Self::Bla | Self::Cra | Self::ReservedIrap)
    }

    #[inline]
    pub(crate) fn is_idr(self) -> bool {
        matches!(self, Self::Idr)
    }

    #[inline]
    pub(crate) fn is_bla(self) -> bool {
        matches!(self, Self::Bla)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_cra(self) -> bool {
        matches!(self, Self::Cra)
    }

    #[inline]
    pub(crate) fn is_rasl(self) -> bool {
        matches!(self, Self::Rasl)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_radl(self) -> bool {
        matches!(self, Self::Radl)
    }
}

/// Long-term reference picture identifier derived in ITU-T H.265 §8.3.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LongTermPoc {
    /// Full `PicOrderCntVal` when `delta_poc_msb_present` is `true`, or
    /// `PicOrderCntLsb` only when `delta_poc_msb_present` is `false`.
    pub poc: i32,
    /// Whether `delta_poc_msb_present_flag` was set (`CurrDeltaPocMsbPresentFlag`
    /// or `FollDeltaPocMsbPresentFlag`).
    pub delta_poc_msb_present: bool,
}

/// Derived Reference Picture Set lists for a picture (ITU-T H.265 §8.3.2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DerivedRps {
    pub poc_st_curr_before: Vec<i32>,
    pub poc_st_curr_after: Vec<i32>,
    pub poc_st_foll: Vec<i32>,
    pub poc_lt_curr: Vec<LongTermPoc>,
    pub poc_lt_foll: Vec<LongTermPoc>,
}

/// Per-picture POC, RPS, and IRAP/RASL classification output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PictureOrderInfo {
    pub kind: PictureKind,
    pub is_irap: bool,
    pub is_idr: bool,
    /// `true` if this picture is not a sub-layer non-reference (SLNR) picture.
    pub is_reference: bool,
    /// Derived `NoRaslOutputFlag` for IRAP pictures (`false` for non-IRAP).
    pub no_rasl_output_flag: bool,
    /// `true` when this is a RASL picture whose associated IRAP picture had
    /// `NoRaslOutputFlag == 1`, meaning the decoder must skip it.
    pub skip_rasl: bool,
    pub pic_order_cnt_msb: i32,
    pub pic_order_cnt_lsb: u16,
    pub pic_order_cnt_val: i32,
    pub rps: DerivedRps,
}

/// Stateful per-picture tracker computing HEVC Picture Order Count (§8.3.1),
/// Reference Picture Sets (§8.3.2), and IRAP/RASL skipping (§8.1.3).
#[derive(Debug, Clone, Default)]
pub(crate) struct PocRpsTracker {
    has_decoded_picture: bool,
    after_eos: bool,
    associated_irap_no_rasl_output_flag: bool,
    prev_tid0_poc_lsb: i32,
    prev_tid0_poc_msb: i32,
}

impl PocRpsTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Resets all decoding-order state (e.g. when seeking to a new stream position).
    /// A CRA picture immediately following `reset()` will receive `NoRaslOutputFlag = 1`.
    #[allow(dead_code)]
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Notifies the tracker that an `EOS_NUT` (or `EOB_NUT`) NAL unit was seen.
    /// Per ITU-T H.265 §8.1.3, the next IRAP picture will receive `NoRaslOutputFlag = 1`.
    pub(crate) fn notify_eos(&mut self) {
        self.after_eos = true;
    }

    /// Convenience wrapper taking a parsed first [`SliceSegment`] of a picture.
    pub(crate) fn process_slice(
        &mut self,
        slice: &SliceSegment,
    ) -> Result<PictureOrderInfo, ParserErrorH265> {
        self.process_picture(slice.nal_header, &slice.header, &slice.sps)
    }

    /// Computes POC, derived RPS lists, picture kind, and RASL skip decision for
    /// one coded picture (given its first independent slice segment header).
    pub(crate) fn process_picture(
        &mut self,
        nal_header: NalUnitHeader,
        slice_header: &SliceSegmentHeader,
        sps: &Sps,
    ) -> Result<PictureOrderInfo, ParserErrorH265> {
        let Some(indep) = &slice_header.independent else {
            return Err(ParserErrorH265::InvalidSliceHeader(
                "expected independent slice segment header for POC/RPS derivation",
            ));
        };

        let nal_type = nal_header.nal_unit_type;
        let kind = PictureKind::from_nal_unit_type(nal_type);
        let is_irap = kind.is_irap();
        let is_idr = kind.is_idr();
        let is_reference = !nal_type.is_sub_layer_non_ref();

        // §8.1.3: NoRaslOutputFlag derivation.
        let no_rasl_output_flag = if is_idr || kind.is_bla() {
            true
        } else if is_irap {
            !self.has_decoded_picture || self.after_eos
        } else {
            false
        };

        if is_irap {
            self.associated_irap_no_rasl_output_flag = no_rasl_output_flag;
        }

        let skip_rasl = kind.is_rasl() && self.associated_irap_no_rasl_output_flag;

        // §8.3.1: Decoding process for picture order count.
        let max_poc_lsb = sps.max_pic_order_cnt_lsb();
        let poc_lsb_u16 = if is_idr {
            0
        } else {
            indep.slice_pic_order_cnt_lsb
        };
        let poc_lsb = i32::from(poc_lsb_u16);

        let poc_msb = if is_irap && no_rasl_output_flag {
            0
        } else {
            let half_max = max_poc_lsb / 2;
            if poc_lsb < self.prev_tid0_poc_lsb && (self.prev_tid0_poc_lsb - poc_lsb) >= half_max {
                self.prev_tid0_poc_msb.wrapping_add(max_poc_lsb)
            } else if poc_lsb > self.prev_tid0_poc_lsb
                && (poc_lsb - self.prev_tid0_poc_lsb) > half_max
            {
                self.prev_tid0_poc_msb.wrapping_sub(max_poc_lsb)
            } else {
                self.prev_tid0_poc_msb
            }
        };

        let pic_order_cnt_val = poc_msb.wrapping_add(poc_lsb);

        // §8.3.1: prevTid0Pic is the previous picture with TemporalId == 0 that is
        // not a RASL, RADL, or SLNR picture.
        if nal_header.temporal_id == 0
            && !nal_type.is_rasl()
            && !nal_type.is_radl()
            && !nal_type.is_sub_layer_non_ref()
        {
            self.prev_tid0_poc_lsb = poc_lsb;
            self.prev_tid0_poc_msb = poc_msb;
        }

        self.has_decoded_picture = true;
        self.after_eos = false;

        // §8.3.2: Decoding process for reference picture set.
        let rps = if is_idr {
            DerivedRps::default()
        } else {
            let mut rps = DerivedRps::default();

            if let Some(st_rps) = &indep.short_term_ref_pic_set {
                for (&delta_poc, &used) in st_rps
                    .negative_delta_pocs()
                    .iter()
                    .zip(st_rps.negative_used_flags())
                {
                    let ref_poc = pic_order_cnt_val.wrapping_add(delta_poc);
                    if used {
                        rps.poc_st_curr_before.push(ref_poc);
                    } else {
                        rps.poc_st_foll.push(ref_poc);
                    }
                }

                for (&delta_poc, &used) in st_rps
                    .positive_delta_pocs()
                    .iter()
                    .zip(st_rps.positive_used_flags())
                {
                    let ref_poc = pic_order_cnt_val.wrapping_add(delta_poc);
                    if used {
                        rps.poc_st_curr_after.push(ref_poc);
                    } else {
                        rps.poc_st_foll.push(ref_poc);
                    }
                }
            }

            for lt in &indep.long_term_ref_pics {
                let poc = if lt.delta_poc_msb_present_flag {
                    // PocLt = PocLsbLt + PicOrderCntVal - DeltaPocMsbCycleLt * MaxPicOrderCntLsb
                    //         - (PicOrderCntVal & (MaxPicOrderCntLsb - 1))
                    // Note: PicOrderCntVal - (PicOrderCntVal & (MaxPicOrderCntLsb - 1)) == PicOrderCntMsb.
                    poc_msb
                        .wrapping_sub(
                            (lt.accumulated_delta_poc_msb_cycle_lt as i32)
                                .wrapping_mul(max_poc_lsb),
                        )
                        .wrapping_add(i32::from(lt.poc_lsb_lt))
                } else {
                    i32::from(lt.poc_lsb_lt)
                };

                let entry = LongTermPoc {
                    poc,
                    delta_poc_msb_present: lt.delta_poc_msb_present_flag,
                };
                if lt.used_by_curr_pic_lt_flag {
                    rps.poc_lt_curr.push(entry);
                } else {
                    rps.poc_lt_foll.push(entry);
                }
            }

            rps
        };

        Ok(PictureOrderInfo {
            kind,
            is_irap,
            is_idr,
            is_reference,
            no_rasl_output_flag,
            skip_rasl,
            pic_order_cnt_msb: poc_msb,
            pic_order_cnt_lsb: poc_lsb_u16,
            pic_order_cnt_val,
            rps,
        })
    }
}
