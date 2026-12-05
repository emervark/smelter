use thiserror::Error;

/// Maximum number of RBSP bytes needed when extracting a slice segment header
/// up to `slice_temporal_mvp_enabled_flag`.
///
/// Even with the maximum number of short-term (15) and long-term (15) reference
/// picture entries and worst-case Exp-Golomb code lengths, the slice header
/// prefix is well under 512 bytes, so 4096 bytes provides generous headroom
/// without copying multi-hundred-kilobyte slice payloads.
pub(crate) const MAX_SLICE_HEADER_RBSP_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BitstreamError {
    #[error("unexpected end of RBSP bitstream")]
    UnexpectedEof,

    #[error("invalid bit read width {0} (must be <= {1})")]
    InvalidBitWidth(u8, u8),

    #[error("Exp-Golomb code overflows 32-bit integer")]
    ExpGolombOverflow,

    #[error("invalid RBSP trailing bits")]
    InvalidTrailingBits,
}

/// Extracts an RBSP (Raw Byte Sequence Payload) from a NAL unit payload by
/// removing `0x03` emulation-prevention bytes from `0x00 0x00 0x03` sequences
/// (ITU-T H.265 §7.3.1.1).
///
/// The input slice should begin *after* the 2-byte HEVC NAL unit header.
pub(crate) fn extract_rbsp(nal_payload: &[u8]) -> Vec<u8> {
    extract_rbsp_prefix(nal_payload, nal_payload.len())
}

/// Extracts at most `max_rbsp_bytes` RBSP bytes from `nal_payload`, removing
/// `0x03` emulation-prevention bytes per ITU-T H.265 §7.3.1.1.
pub(crate) fn extract_rbsp_prefix(nal_payload: &[u8], max_rbsp_bytes: usize) -> Vec<u8> {
    let cap = nal_payload.len().min(max_rbsp_bytes);
    let mut rbsp = Vec::with_capacity(cap);
    let mut i = 0;

    while i < nal_payload.len() && rbsp.len() < max_rbsp_bytes {
        if i + 2 < nal_payload.len()
            && nal_payload[i] == 0x00
            && nal_payload[i + 1] == 0x00
            && nal_payload[i + 2] == 0x03
        {
            rbsp.push(0x00);
            if rbsp.len() < max_rbsp_bytes {
                rbsp.push(0x00);
            }
            i += 3;
        } else {
            rbsp.push(nal_payload[i]);
            i += 1;
        }
    }

    rbsp
}

/// Bit-level reader over an extracted RBSP byte slice.
///
/// All bit positions reported by this reader are in RBSP terms (i.e. with
/// emulation-prevention `0x03` bytes excluded).
#[derive(Debug, Clone)]
pub(crate) struct BitReader<'a> {
    rbsp: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(rbsp: &'a [u8]) -> Self {
        Self {
            rbsp,
            bit_pos: 0,
            total_bits: rbsp.len().saturating_mul(8),
        }
    }

    /// Current bit offset from the start of the RBSP slice (emulation-prevention
    /// bytes are not counted).
    #[inline]
    pub(crate) fn bit_position(&self) -> usize {
        self.bit_pos
    }

    /// Remaining unread bits in the RBSP slice.
    #[inline]
    pub(crate) fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    /// Returns `true` if the current bit position is on a byte boundary.
    #[inline]
    pub(crate) fn is_byte_aligned(&self) -> bool {
        self.bit_pos % 8 == 0
    }

    /// Reads a single bit (`u(1)` / `f(1)`).
    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<bool, BitstreamError> {
        if self.bit_pos >= self.total_bits {
            return Err(BitstreamError::UnexpectedEof);
        }
        let byte = self.rbsp[self.bit_pos / 8];
        let shift = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        Ok(((byte >> shift) & 1) != 0)
    }

    /// Reads `n` bits (`u(n)`) as an unsigned 32-bit integer (`0 <= n <= 32`).
    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u32, BitstreamError> {
        if n > 32 {
            return Err(BitstreamError::InvalidBitWidth(n, 32));
        }
        if n == 0 {
            return Ok(0);
        }
        let count = usize::from(n);
        if count > self.bits_remaining() {
            return Err(BitstreamError::UnexpectedEof);
        }

        let mut value = 0u32;
        let mut remaining = count;
        while remaining > 0 {
            let byte_idx = self.bit_pos / 8;
            let bit_in_byte = self.bit_pos % 8;
            let avail = 8 - bit_in_byte;
            let take = remaining.min(avail);

            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let bits = (self.rbsp[byte_idx] >> shift) & mask;

            value = (value << take) | u32::from(bits);
            self.bit_pos += take;
            remaining -= take;
        }

        Ok(value)
    }

    /// Reads `n` bits (`u(n)`) as an unsigned 64-bit integer (`0 <= n <= 64`).
    pub(crate) fn read_bits_u64(&mut self, n: u8) -> Result<u64, BitstreamError> {
        if n > 64 {
            return Err(BitstreamError::InvalidBitWidth(n, 64));
        }
        if n <= 32 {
            return Ok(u64::from(self.read_bits(n)?));
        }
        let hi_bits = n - 32;
        let hi = u64::from(self.read_bits(hi_bits)?);
        let lo = u64::from(self.read_bits(32)?);
        Ok((hi << 32) | lo)
    }

    /// Skips `n` bits without decoding them.
    pub(crate) fn skip_bits(&mut self, n: usize) -> Result<(), BitstreamError> {
        if n > self.bits_remaining() {
            return Err(BitstreamError::UnexpectedEof);
        }
        self.bit_pos += n;
        Ok(())
    }

    /// Reads an unsigned Exp-Golomb coded integer (`ue(v)`, ITU-T H.265 §9.2).
    pub(crate) fn read_ue(&mut self) -> Result<u32, BitstreamError> {
        let mut leading_zeros = 0u8;
        while !self.read_bit()? {
            leading_zeros += 1;
            if leading_zeros > 32 {
                return Err(BitstreamError::ExpGolombOverflow);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = u64::from(self.read_bits(leading_zeros)?);
        let value = ((1u64 << leading_zeros) - 1) + suffix;
        u32::try_from(value).map_err(|_| BitstreamError::ExpGolombOverflow)
    }

    /// Reads a signed Exp-Golomb coded integer (`se(v)`, ITU-T H.265 §9.2.1).
    pub(crate) fn read_se(&mut self) -> Result<i32, BitstreamError> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            return Ok(0);
        }
        if code_num % 2 == 1 {
            let mag = u64::from(code_num).div_ceil(2);
            i32::try_from(mag).map_err(|_| BitstreamError::ExpGolombOverflow)
        } else {
            let mag = i64::from(code_num) / 2;
            i32::try_from(-mag).map_err(|_| BitstreamError::ExpGolombOverflow)
        }
    }

    /// Advances to the next byte boundary if not already byte-aligned.
    #[allow(dead_code)]
    pub(crate) fn byte_align(&mut self) -> Result<(), BitstreamError> {
        let rem = self.bit_pos % 8;
        if rem != 0 {
            self.skip_bits(8 - rem)?;
        }
        Ok(())
    }

    /// Consumes `rbsp_trailing_bits()` (ITU-T H.265 §7.3.2.11): one stop bit
    /// equal to `1`, followed by zero bits until byte-aligned.
    pub(crate) fn read_rbsp_trailing_bits(&mut self) -> Result<(), BitstreamError> {
        if !self.read_bit()? {
            return Err(BitstreamError::InvalidTrailingBits);
        }
        while !self.is_byte_aligned() {
            if self.read_bit()? {
                return Err(BitstreamError::InvalidTrailingBits);
            }
        }
        Ok(())
    }

    /// Implements `more_rbsp_data()` (ITU-T H.265 §7.2).
    ///
    /// Returns `true` if there is unread RBSP data before the final
    /// `rbsp_stop_one_bit` of `rbsp_trailing_bits()`.
    #[allow(dead_code)]
    pub(crate) fn more_rbsp_data(&self) -> bool {
        if self.bit_pos >= self.total_bits {
            return false;
        }
        let Some(last_nonzero_idx) = self.rbsp.iter().rposition(|&b| b != 0) else {
            return false;
        };
        let last_byte = self.rbsp[last_nonzero_idx];
        let trailing_zeros = last_byte.trailing_zeros() as usize;
        let stop_bit_pos = last_nonzero_idx * 8 + (7 - trailing_zeros);
        self.bit_pos < stop_bit_pos
    }
}

/// Computes `Ceil(Log2(n))` for `n >= 1` (`0` when `n <= 1`).
#[inline]
pub(crate) fn ceil_log2(n: u32) -> u8 {
    if n <= 1 {
        0
    } else {
        (u32::BITS - (n - 1).leading_zeros()) as u8
    }
}
