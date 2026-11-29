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
