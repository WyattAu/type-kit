//! Fixed-point decimals with an explicit rounding policy.
//!
//! [`Fixed`] stores an exact integer `raw` meaning `raw / 10^SCALE`; all
//! arithmetic is exact checked `i128` math. Every lossy operation (`mul`,
//! `div`, `try_from_f64`) takes a [`Round`] argument — there is no global
//! default, so the rounding policy at a call site is always visible.
//!
//! Hot path contract: no panics, no allocation, no syscalls, `no_std`,
//! zero runtime dependencies. Overflow and unrepresentable results return
//! [`Option::None`] and never wrap. The naive decimal-digit reference lives
//! in [`oracle`] and is kept forever for differential testing.
//!
//! ```
//! use type_fixed::{Fixed, Round};
//!
//! let a = Fixed::<2>::from_parts(1, "23").unwrap();
//! let b = Fixed::<2>::from_parts(1, "23").unwrap();
//! assert_eq!(a.add(b).map(|s| s.to_string()), Some("2.46".to_string()));
//!
//! // 2.55 * 0.01 = 0.0255: to two places the remainder beyond the tie
//! // (55 of 100) rounds up under every policy, HalfEven included.
//! let c = Fixed::<2>::from_i128_raw(255).mul(Fixed::<2>::from_i128_raw(1), Round::HalfEven);
//! assert_eq!(c.map(|v| v.to_string()), Some("0.03".to_string()));
//!
//! // Half-even tie at one place: 0.5 * 0.1 = 0.05 -> 0.0 (0 is even).
//! let d = Fixed::<1>::from_i128_raw(5).mul(Fixed::<1>::from_i128_raw(1), Round::HalfEven);
//! assert_eq!(d.map(|v| v.to_string()), Some("0.0".to_string()));
//! ```

#![no_std]

use core::fmt;

pub mod oracle;

#[cfg(kani)]
mod verify;

mod bits;

use bits::widen;

/// Rounding policy, always passed explicitly to lossy operations.
///
/// `Floor`/`Ceil` are mathematical (toward negative/positive infinity), so
/// negative operands round their *magnitude* in the opposite direction.
/// `HalfEven` is banker's rounding on the magnitude; ties go to the even
/// quotient, which is sign-symmetric and matches Python's
/// `decimal.ROUND_HALF_EVEN` on the differential test grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Round {
    /// Round toward negative infinity (magnitude up when negative).
    Floor,
    /// Round toward positive infinity (magnitude down when negative).
    Ceil,
    /// Banker's rounding: nearest, ties to even quotient.
    HalfEven,
}

/// Exact fixed-point decimal with `SCALE` fractional digits.
///
/// The stored [`i128`] `raw` means `raw / 10^SCALE`. Ordering derives from
/// `raw`, which is correct because every instance of `Fixed::<S>` shares
/// one scale. Construct via [`Fixed::from_i128_raw`] (any raw) or
/// [`Fixed::from_parts`] (exact decimal string).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Fixed<const SCALE: u32> {
    raw: i128,
}

impl<const SCALE: u32> Fixed<SCALE> {
    /// Wrap a raw integer meaning `raw / 10^SCALE` directly.
    ///
    /// Total and infallible: any `i128` is a valid fixed-point value.
    #[must_use]
    pub const fn from_i128_raw(raw: i128) -> Self {
        Self { raw }
    }

    /// The exact underlying integer (`raw / 10^SCALE` is the value).
    #[must_use]
    pub const fn raw(self) -> i128 {
        self.raw
    }

    /// Parse an exact decimal from an integer part plus a fraction-digit
    /// string, e.g. `from_parts(-2, "50")` is `-2.50`.
    ///
    /// Returns `None` when `frac_digits` is longer than `SCALE`, contains
    /// a non-ASCII-digit byte, or the composed value overflows `i128`.
    /// The empty string is accepted as a zero fraction; the sign of `int`
    /// applies to the whole value.
    #[must_use]
    pub fn from_parts(int: i64, frac_digits: &str) -> Option<Self> {
        let pow = 10i128.checked_pow(SCALE)?;
        let int_wide = i128::from(int).checked_mul(pow)?;
        let max_digits = usize::try_from(SCALE).ok()?;
        let mut frac: i128 = 0;
        for (index, byte) in frac_digits.bytes().enumerate() {
            if index >= max_digits || !byte.is_ascii_digit() {
                return None;
            }
            // digit byte checked above, so the subtraction cannot wrap
            let digit = i128::from(byte - b'0');
            frac = frac.checked_mul(10)?.checked_add(digit)?;
        }
        if int < 0 {
            int_wide.checked_sub(frac).map(Self::from_i128_raw)
        } else {
            int_wide.checked_add(frac).map(Self::from_i128_raw)
        }
    }

    /// Exact addition; `None` on `i128` overflow of the raw sum.
    #[must_use]
    pub const fn add(self, rhs: Self) -> Option<Self> {
        match self.raw.checked_add(rhs.raw) {
            Some(raw) => Some(Self { raw }),
            None => None,
        }
    }

    /// Exact subtraction; `None` on `i128` overflow of the raw difference.
    #[must_use]
    pub const fn sub(self, rhs: Self) -> Option<Self> {
        match self.raw.checked_sub(rhs.raw) {
            Some(raw) => Some(Self { raw }),
            None => None,
        }
    }

    /// Multiply, rounding the exact quotient `a.raw * b.raw / 10^SCALE`
    /// with the given policy (a product of two scale-`SCALE` values has
    /// scale `2*SCALE`, so the result raw divides by one power of ten).
    ///
    /// Requires `SCALE <= 38` so the denominator fits `u128`; larger
    /// scales return `None` (documented limit, see crate metadata notes).
    /// Returns `None` when the rounded quotient cannot be represented.
    #[must_use]
    pub fn mul(self, rhs: Self, round: Round) -> Option<Self> {
        let den = 10u128.checked_pow(SCALE)?;
        let negative = (self.raw < 0) ^ (rhs.raw < 0);
        let num = widen(self.raw.unsigned_abs(), rhs.raw.unsigned_abs());
        let (quot, rem) = bits::divmod256_checked(num.0, num.1, den)?;
        finalize(quot, rem, den, round, negative).map(Self::from_i128_raw)
    }

    /// Divide, rounding the exact quotient `self / rhs` (scaled by
    /// `10^SCALE` on the dividend) with the given policy.
    ///
    /// Requires `SCALE <= 38`; larger scales return `None`. Division by
    /// zero and unrepresentable quotients return `None`.
    #[must_use]
    pub fn div(self, rhs: Self, round: Round) -> Option<Self> {
        let pow10 = 10u128.checked_pow(SCALE)?;
        if rhs.raw == 0 {
            return None;
        }
        let negative = (self.raw < 0) ^ (rhs.raw < 0);
        let num = widen(self.raw.unsigned_abs(), pow10);
        let den = rhs.raw.unsigned_abs();
        let (quot, rem) = bits::divmod256_checked(num.0, num.1, den)?;
        finalize(quot, rem, den, round, negative).map(Self::from_i128_raw)
    }

    /// Lossy bridge from `f64`, documented as lossy: the binary floating
    /// value `m * 2^e` is an exact rational, and `raw = round(value * 10^SCALE)`
    /// is computed exactly with 256-bit integer math (no float arithmetic).
    ///
    /// Returns `None` for non-finite input, for `SCALE > 54` (`5^SCALE`
    /// must fit `u128`), and when the rounded value cannot be represented
    /// in `i128` (e.g. `1e300`).
    #[must_use]
    pub fn try_from_f64(value: f64, round: Round) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let pow5 = 5u128.checked_pow(SCALE)?;
        let word = u128::from(value.to_bits());
        let negative = word >> 63 == 1;
        // exponent field <= 2047: truncation cast is exact
        #[allow(clippy::cast_possible_truncation)]
        let biased = ((word >> 52) & 0x7ff) as u32;
        let mant_field = word & ((1u128 << 52) - 1);
        // exact value = mant * 2^exp (sign carried separately)
        let (mant, exp): (u128, i64) = if biased == 0 {
            (mant_field, -1074)
        } else {
            // 2046 - 1075 = 971 is the largest finite exponent
            (mant_field | (1u128 << 52), i64::from(biased) - 1075)
        };
        if mant == 0 {
            return Some(Self::from_i128_raw(0));
        }
        // raw target = mant * 5^SCALE * 2^(exp + SCALE): the 5^SCALE factor
        // absorbs the decimal shift, so no division by 10^SCALE ever happens
        let prod = widen(mant, pow5);
        let shift_exp = exp + i64::from(SCALE);
        if shift_exp >= 0 {
            // exact integer: no rounding, only representability bounds
            let up_shift = u32::try_from(shift_exp).ok()?;
            let (num_hi, num_lo) = bits::shl256_checked(prod.0, prod.1, up_shift)?;
            if num_hi != 0 {
                return None;
            }
            apply_sign_and_bounds(num_lo, negative).map(Self::from_i128_raw)
        } else {
            // divisor is a power of two: shift and compare remainder bits
            let down_shift = u32::try_from(-shift_exp).ok()?;
            let (quot_hi, quot_lo) = bits::shr256(prod.0, prod.1, down_shift);
            if quot_hi != 0 {
                return None;
            }
            let half_bit = bits::bit256(prod.0, prod.1, down_shift - 1);
            let lower_nonzero = bits::low_bits_nonzero(prod.0, prod.1, down_shift - 1);
            let up = match round {
                Round::Floor => negative && (half_bit == 1 || lower_nonzero),
                Round::Ceil => !negative && (half_bit == 1 || lower_nonzero),
                Round::HalfEven => {
                    if half_bit == 0 {
                        false
                    } else if lower_nonzero {
                        true
                    } else {
                        quot_lo % 2 == 1
                    }
                }
            };
            let quot = if up { bump(quot_lo)? } else { quot_lo };
            apply_sign_and_bounds(quot, negative).map(Self::from_i128_raw)
        }
    }
}

impl<const SCALE: u32> fmt::Display for Fixed<SCALE> {
    /// Exact decimal expansion with exactly `SCALE` fractional digits,
    /// e.g. raw `-150` at scale 2 prints `-1.50`. No float conversion.
    ///
    /// Scales above 38 cannot express `10^SCALE` and fall back to the
    /// scientific form `<raw>e-<SCALE>` (unconstructible via [`Fixed::from_parts`],
    /// reachable only through [`Fixed::from_i128_raw`] with an absurd scale).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(pow) = 10u128.checked_pow(SCALE) else {
            return write!(f, "{}e-{SCALE}", self.raw);
        };
        let mag = self.raw.unsigned_abs();
        if self.raw < 0 {
            f.write_str("-")?;
        }
        let int_part = mag / pow;
        let frac_part = mag % pow;
        write!(f, "{int_part}")?;
        if SCALE == 0 {
            return Ok(());
        }
        f.write_str(".")?;
        // most significant fraction digit first; pow10 for digit at position p
        let mut place = pow / 10;
        for _ in 0..SCALE {
            write!(f, "{}", (frac_part / place) % 10)?;
            place /= 10;
        }
        Ok(())
    }
}

/// Checked `q + 1` in the magnitude domain; `None` only when the bumped
/// magnitude leaves `u128`, which cannot fit `i128` either.
const fn bump(q: u128) -> Option<u128> {
    q.checked_add(1)
}

/// Apply the sign to a rounded magnitude with exact `i128` bounds.
///
/// `q == 2^127` maps to [`i128::MIN`] when negative (reachable, e.g.
/// `mul(-10^(2S), i128::MIN)`), and to `None` when positive.
const fn apply_sign_and_bounds(q: u128, negative: bool) -> Option<i128> {
    const MAX_MAG: u128 = (i128::MAX as u128) + 1; // 2^127
    if negative {
        if q > MAX_MAG {
            None
        } else if q == MAX_MAG {
            Some(i128::MIN)
        } else {
            // bound checked above: q < 2^127 fits i128
            #[allow(clippy::cast_possible_wrap)]
            Some(-(q as i128))
        }
    } else if q > (i128::MAX as u128) {
        None
    } else {
        // bound checked above: q <= i128::MAX
        #[allow(clippy::cast_possible_wrap)]
        Some(q as i128)
    }
}

/// Round a magnitude quotient `q + r/d` (with `r < d < 2^128`) per policy,
/// then sign and bound-check.
///
/// This is the shared policy core: `mul`, `div`, and the denominator form
/// of `try_from_f64` all route through it; `oracle` converts its digit
/// remainders to this `(q, r, d)` form so the rounding semantics have a
/// single definition (validated independently by the 1-ulp property tests).
const fn finalize(q: u128, r: u128, d: u128, round: Round, negative: bool) -> Option<i128> {
    let up = match round {
        // toward -inf: a negative magnitude grows
        Round::Floor => negative && r != 0,
        // toward +inf: a positive magnitude grows
        Round::Ceil => !negative && r != 0,
        Round::HalfEven => {
            // r < d <= 2^127 in every caller, so 2r fits u128
            let twice = 2 * r;
            if twice > d {
                true
            } else if twice < d {
                false
            } else {
                q % 2 == 1
            }
        }
    };
    let q = if up {
        match bump(q) {
            Some(v) => v,
            None => return None,
        }
    } else {
        q
    };
    apply_sign_and_bounds(q, negative)
}
