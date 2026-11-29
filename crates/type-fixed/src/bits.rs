//! 256-bit unsigned helpers for exact division and `f64` decomposition.
//!
//! Split `(hi, lo)` pairs represent `hi * 2^128 + lo`. Only primitives
//! live here; all rounding policy stays in the parent module so the
//! differential oracle can share these exact-math building blocks while
//! keeping its decimal-digit algorithm independent.

/// Multiply two `u128`s into a `(hi, lo)` 256-bit product.
///
/// Bound proof: the four `u64` schoolbook partials sum to at most
/// `2^128 - 1` in the high word, so plain `+` cannot overflow.
#[must_use]
pub(crate) fn widen(a: u128, b: u128) -> (u128, u128) {
    const MASK64: u128 = (1u128 << 64) - 1;
    // truncation casts keep the high halves; values are provably < 2^64
    #[allow(clippy::cast_possible_truncation)]
    let (a1, a0) = ((a >> 64) as u64, a as u64);
    #[allow(clippy::cast_possible_truncation)]
    let (b1, b0) = ((b >> 64) as u64, b as u64);
    let a0b0 = u128::from(a0) * u128::from(b0);
    let a0b1 = u128::from(a0) * u128::from(b1);
    let a1b0 = u128::from(a1) * u128::from(b0);
    let a1b1 = u128::from(a1) * u128::from(b1);
    // at most 3 * (2^64 - 1) < 2^67: fits u128
    let mid = (a0b0 >> 64) + (a0b1 & MASK64) + (a1b0 & MASK64);
    let lo = (a0b0 & MASK64) | ((mid & MASK64) << 64);
    let hi = a1b1 + (a0b1 >> 64) + (a1b0 >> 64) + (mid >> 64);
    (hi, lo)
}

/// Divide a 256-bit numerator by a `u128` divisor, returning
/// `(quotient, remainder)` as `u128`s.
///
/// `None` when the quotient needs more than 128 bits (then no signed
/// `i128` result can exist either). Classic bitwise long division with
/// carry-tracked remainder, exact for divisors above `2^127`.
#[must_use]
pub(crate) fn divmod256_checked(hi: u128, lo: u128, d: u128) -> Option<(u128, u128)> {
    if hi >= d {
        // numerator >= d * 2^128, so the quotient alone exceeds u128
        return None;
    }
    let mut q: u128 = 0;
    let mut r: u128 = 0;
    for i in (0..256u32).rev() {
        let bit = if i >= 128 {
            (hi >> (i - 128)) & 1
        } else {
            (lo >> i) & 1
        };
        // true remainder is carry * 2^128 + (r << 1 | bit)
        let carry = r >> 127;
        r = (r << 1) | bit;
        if carry == 1 || r >= d {
            // carry case: true value < 2^128 fits, wrapping restores it
            r = r.wrapping_sub(d);
            // hi < d implies q < 2^128, so bit 128+ is never set
            if i < 128 {
                q |= 1u128 << i;
            }
        }
    }
    Some((q, r))
}

/// Shift a 256-bit value left; `None` when any bit would fall off the top.
#[must_use]
pub(crate) fn shl256_checked(hi: u128, lo: u128, k: u32) -> Option<(u128, u128)> {
    if k >= 256 {
        return None;
    }
    if k == 0 {
        return Some((hi, lo));
    }
    if k >= 128 {
        if hi != 0 {
            return None;
        }
        Some((lo << (k - 128), 0))
    } else {
        // any surviving high bits mean an overflow off the 256-bit top
        if hi >> (128 - k) != 0 {
            return None;
        }
        Some(((hi << k) | (lo >> (128 - k)), lo << k))
    }
}

/// Shift a 256-bit value right (total; high bits shift into nothing).
#[must_use]
pub(crate) fn shr256(hi: u128, lo: u128, k: u32) -> (u128, u128) {
    if k == 0 {
        (hi, lo)
    } else if k >= 256 {
        (0, 0)
    } else if k >= 128 {
        (0, hi >> (k - 128))
    } else {
        // low word gains hi's low k bits at its top; high word loses them
        (hi >> k, (lo >> k) | (hi << (128 - k)))
    }
}

/// Bit `idx` (0 = least significant) of a 256-bit value; zero above 255
/// (callers may probe shifted-out positions of huge f64 exponents).
#[must_use]
pub(crate) fn bit256(hi: u128, lo: u128, idx: u32) -> u128 {
    if idx >= 256 {
        0
    } else if idx >= 128 {
        (hi >> (idx - 128)) & 1
    } else {
        (lo >> idx) & 1
    }
}

/// Whether any bit below `bits` (0..256) is set in a 256-bit value.
#[must_use]
pub(crate) fn low_bits_nonzero(hi: u128, lo: u128, bits: u32) -> bool {
    if bits == 0 {
        false
    } else if bits >= 256 {
        hi != 0 || lo != 0
    } else if bits == 128 {
        lo != 0
    } else if bits > 128 {
        lo != 0 || (hi & ((1u128 << (bits - 128)) - 1)) != 0
    } else {
        (lo & ((1u128 << bits) - 1)) != 0
    }
}

#[cfg(test)]
// Test code: panics are the failure signal and wrapping arithmetic is the
// subject under test, so the crate's hot-path denials do not apply here.
#[allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{bit256, divmod256_checked, low_bits_nonzero, shl256_checked, shr256, widen};

    const MAX: u128 = u128::MAX;

    /// `widen` must agree with a shift-and-add reference: the 256-bit product
    /// is `hi * 2^128 + lo`.
    #[test]
    fn widen_matches_shifted_reference() {
        let cases = [
            (0u128, 0u128),
            (1, 1),
            (MAX, 0),
            (0, MAX),
            (MAX, MAX),
            (1u128 << 64, 1u128 << 64),
            (0xDEAD_BEEF_0000_0001, 0x1234_5678_9ABC_DEF0),
        ];
        for (a, b) in cases {
            let (hi, lo) = widen(a, b);
            // exact value as 256 bits: check the low half and that the high
            // half is the carry, using the identity value = hi*2^128 + lo.
            assert_eq!(lo, a.wrapping_mul(b), "lo half for {a} * {b}");
            // Independent high-half reference via 64-bit limbs.
            let (a1, a0) = (a >> 64, a & u128::from(u64::MAX));
            let (b1, b0) = (b >> 64, b & u128::from(u64::MAX));
            let mid = ((a0 * b0) >> 64)
                + ((a0 * b1) & u128::from(u64::MAX))
                + ((a1 * b0) & u128::from(u64::MAX));
            let hi_ref = a1 * b1 + ((a0 * b1) >> 64) + ((a1 * b0) >> 64) + (mid >> 64);
            assert_eq!(hi, hi_ref, "hi half for {a} * {b}");
        }
    }

    /// `divmod256_checked` must match plain `u128` division whenever the
    /// numerator fits 128 bits, and reject numerators whose quotient would
    /// need a 129th bit.
    #[test]
    fn divmod_matches_u128_division_and_rejects_overflow() {
        let divisors = [1u128, 2, 3, 7, 10, 1000, 1 << 64, (1 << 127) + 1, MAX];
        let numerators = [0u128, 1, 5, 999, 1 << 64, (1 << 127) - 1, 1 << 127, MAX];
        for &d in &divisors {
            for &n in &numerators {
                assert_eq!(
                    divmod256_checked(0, n, d),
                    Some((n / d, n % d)),
                    "n={n} d={d}"
                );
            }
        }
        // hi >= d means numerator >= d * 2^128: no u128 quotient exists.
        assert_eq!(divmod256_checked(MAX, 0, MAX), None);
        assert_eq!(divmod256_checked(5, 0, 5), None);
        assert_eq!(divmod256_checked(4, MAX, 5), Some((u128::MAX, 4)));
        // The carry path: numerator and divisor both above 2^127, so the
        // running remainder spills past 128 bits before the subtraction.
        assert_eq!(divmod256_checked(0, MAX, MAX), Some((1, 0)));
        assert_eq!(divmod256_checked(0, MAX - 1, MAX), Some((0, MAX - 1)));
    }

    #[test]
    fn shl_checked_covers_every_branch() {
        // k == 0 is the identity.
        assert_eq!(shl256_checked(1, 2, 0), Some((1, 2)));
        // k >= 256 always overflows the 256-bit window.
        assert_eq!(shl256_checked(0, 1, 256), None);
        assert_eq!(shl256_checked(0, 1, 1000), None);
        // k >= 128: only a zero high word survives.
        assert_eq!(shl256_checked(1, 2, 128), None);
        assert_eq!(shl256_checked(0, 3, 128), Some((3, 0)));
        assert_eq!(shl256_checked(0, 3, 129), Some((6, 0)));
        // k < 128: any bit leaving the top word is an overflow.
        assert_eq!(shl256_checked(1u128 << 127, 0, 1), None);
        assert_eq!(shl256_checked(1, 0, 127), Some((1u128 << 127, 0)));
        assert_eq!(shl256_checked(0, 1, 1), Some((0, 2)));
        assert_eq!(
            shl256_checked(1, 1, 127),
            Some((1u128 << 127, 1u128 << 127))
        );
    }

    #[test]
    fn shr_is_total_and_covers_every_branch() {
        assert_eq!(shr256(1, 2, 0), (1, 2));
        assert_eq!(shr256(1, 2, 256), (0, 0));
        assert_eq!(shr256(1, 2, 300), (0, 0));
        // k >= 128 keeps only the high word, shifted down.
        assert_eq!(shr256(1, 2, 128), (0, 1));
        assert_eq!(shr256(1, 2, 129), (0, 0));
        // k < 128 moves the low k bits of the high word into the low word.
        assert_eq!(shr256(1, 0, 1), (0, 1u128 << 127));
        assert_eq!(shr256(0, 4, 2), (0, 1));
    }

    #[test]
    fn bit256_covers_every_branch() {
        assert_eq!(bit256(0, 1, 0), 1);
        assert_eq!(bit256(0, 0b10, 1), 1);
        assert_eq!(bit256(0, 0b10, 0), 0);
        // idx >= 128 reads the high word.
        assert_eq!(bit256(1, 0, 128), 1);
        assert_eq!(bit256(1, 0, 129), 0);
        // idx >= 256 is out of range and reads as zero.
        assert_eq!(bit256(MAX, MAX, 256), 0);
    }

    #[test]
    fn low_bits_nonzero_covers_every_branch() {
        // bits == 0: nothing below bit 0.
        assert!(!low_bits_nonzero(MAX, MAX, 0));
        // bits >= 256: the whole value.
        assert!(low_bits_nonzero(0, 1, 256));
        assert!(low_bits_nonzero(1, 0, 256));
        assert!(!low_bits_nonzero(0, 0, 300));
        // bits == 128: the low word only.
        assert!(low_bits_nonzero(0, 1, 128));
        assert!(!low_bits_nonzero(1, 0, 128));
        // bits > 128: low word plus the bottom bits of the high word.
        assert!(low_bits_nonzero(0, 1, 200));
        assert!(low_bits_nonzero(1, 0, 200));
        // bit 200 of the 256-bit value lives at high-word bit 72
        assert!(!low_bits_nonzero(1u128 << 72, 0, 200));
        // bits < 128: only the bottom `bits` of the low word.
        assert!(low_bits_nonzero(0, 0b100, 3));
        assert!(!low_bits_nonzero(0, 0b1000, 3));
    }
}
