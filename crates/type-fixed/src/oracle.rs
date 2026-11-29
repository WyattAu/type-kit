//! Naive decimal-digit reference implementations: the forever-oracle.
//!
//! Spec forms, not optimized: schoolbook digit multiplication for `mul`
//! and long division with a digit-string quotient for `div`. These are
//! deliberately *independent formulations* of the parent module's binary
//! 256-bit division — the only shared code is the [`crate::bits::widen`]
//! primitive (and the single-definition rounding core [`finalize`]), so a
//! bug in one algorithm is unlikely to be mirrored in the other.
//!
//! Differential tests (tests/props.rs) compare this module bit-for-bit
//! (including `None` cases) against the optimized forms. Do not optimize
//! this module; do not delete it.

use crate::{bits::widen, finalize, Round};

/// `i128::MAX` has 39 digits; a product or shifted dividend stays under 80.
const DIGIT_CAP: usize = 80;

/// little-endian decimal digits, most entries zero
type Digits = [u8; DIGIT_CAP];

/// Decimal digits of `v`, little-endian. `None` only past `DIGIT_CAP`,
/// unreachable for `u128` (at most 39 digits) but kept total.
fn to_digits(mut v: u128) -> Option<(Digits, usize)> {
    let mut digits = [0u8; DIGIT_CAP];
    let mut len = 0;
    while v > 0 {
        let slot = digits.get_mut(len)?;
        // value < 10: truncation cast is exact
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = (v % 10) as u8;
        }
        v /= 10;
        len += 1;
    }
    Some((digits, len))
}

/// Schoolbook digit multiplication of two little-endian digit runs.
fn mul_digits(a: &[u8], a_len: usize, b: &[u8], b_len: usize) -> Option<Digits> {
    let mut prod = [0u8; DIGIT_CAP];
    for (i, &da) in a.iter().enumerate().take(a_len) {
        let mut carry: u32 = 0;
        for (j, &db) in b.iter().enumerate().take(b_len) {
            let pos = i + j;
            let cur = u32::from(prod.get(pos).copied().unwrap_or(0));
            let sum = cur + u32::from(da) * u32::from(db) + carry;
            let slot = prod.get_mut(pos)?;
            // value < 10: truncation cast is exact
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = (sum % 10) as u8;
            }
            carry = sum / 10;
        }
        let mut pos = i + b_len;
        while carry > 0 {
            let cur = u32::from(prod.get(pos).copied().unwrap_or(0)) + carry;
            let slot = prod.get_mut(pos)?;
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = (cur % 10) as u8;
            }
            carry = cur / 10;
            pos += 1;
        }
    }
    Some(prod)
}

/// Value of the digits at positions >= `cut`, rebuilt high-to-low, as `u128`.
fn digits_above(prod: &[u8], cut: usize) -> Option<u128> {
    let mut acc: u128 = 0;
    for pos in (cut..DIGIT_CAP).rev() {
        let d = u128::from(prod.get(pos).copied().unwrap_or(0));
        acc = acc.checked_mul(10)?.checked_add(d)?;
    }
    Some(acc)
}

/// Oracle for [`crate::Fixed::mul`]: exact product as decimal digits,
/// then split at `scale` and round the remainder per policy.
#[must_use]
pub fn oracle_mul(a: i128, b: i128, scale: u32, round: Round) -> Option<i128> {
    let shift = usize::try_from(scale).ok()?;
    if shift > 38 {
        // mirrors the optimized limit: 10^scale must fit u128
        return None;
    }
    let den = 10u128.checked_pow(u32::try_from(shift).ok()?)?;
    let (da, a_len) = to_digits(a.unsigned_abs())?;
    let (db, b_len) = to_digits(b.unsigned_abs())?;
    let prod = mul_digits(&da, a_len, &db, b_len)?;
    let q = digits_above(&prod, shift)?;
    let r = remainder_below(&prod, shift)?;
    finalize(q, r, den, round, (a < 0) ^ (b < 0))
}

/// Value of the digits at positions < `cut` as `u128` (fits: cut <= 38).
fn remainder_below(prod: &[u8], cut: usize) -> Option<u128> {
    let mut acc: u128 = 0;
    for pos in (0..cut).rev() {
        let d = u128::from(prod.get(pos).copied().unwrap_or(0));
        acc = acc.checked_mul(10)?.checked_add(d)?;
    }
    Some(acc)
}

/// Oracle for [`crate::Fixed::div`]: long division of the digit string
/// `|a|` followed by `scale` zeros by `|b|`, one decimal digit at a time,
/// with the remainder kept as `u128` and quotient steps done by repeated
/// subtraction (a quotient digit is at most 9).
#[must_use]
pub fn oracle_div(a: i128, b: i128, scale: u32, round: Round) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let pad = usize::try_from(scale).ok()?;
    if pad > 38 {
        // mirrors the optimized limit: 10^scale must fit u128
        return None;
    }
    let (da, a_len) = to_digits(a.unsigned_abs())?;
    let divisor = b.unsigned_abs();
    let total = a_len + pad;
    if total > DIGIT_CAP {
        return None;
    }
    // quotient digits accumulate most-significant first
    let mut q_msd = [0u8; DIGIT_CAP];
    let mut q_len = 0;
    let mut r: u128 = 0;
    for pos in (0..total).rev() {
        // the `pad` appended decimal zeros sit at the LOW little-endian
        // indices (value * 10^pad), so digit(pos) sources da[pos - pad]
        let digit = u128::from(if pos >= pad {
            da.get(pos - pad).copied().unwrap_or(0)
        } else {
            0
        });
        // r = r * 10 + digit in 256 bits (r < divisor <= 2^127, so it spills)
        let (hi, lo) = widen(r, 10);
        let (lo, spilled) = lo.overflowing_add(digit);
        let hi = hi + u128::from(spilled);
        // at most 9 subtractions: previous r < divisor
        let mut qd: u128 = 0;
        let mut cur = (hi, lo);
        while cur.0 > 0 || cur.1 >= divisor {
            if cur.1 >= divisor {
                cur = (cur.0, cur.1 - divisor);
            } else {
                cur = (cur.0 - 1, cur.1.wrapping_sub(divisor));
            }
            qd += 1;
        }
        r = cur.1;
        let slot = q_msd.get_mut(q_len)?;
        // qd <= 9: truncation cast is exact
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = qd as u8;
        }
        q_len += 1;
    }
    let mut q: u128 = 0;
    for &digit in q_msd.iter().take(q_len) {
        q = q.checked_mul(10)?.checked_add(u128::from(digit))?;
    }
    finalize(q, r, divisor, round, (a < 0) ^ (b < 0))
}
