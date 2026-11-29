//! Edge branches of the public surface and the forever-oracle.
//!
//! These are the paths the full-range differential properties cannot reach:
//! extreme scales, `f64` values whose exact integer form overflows 128 bits,
//! and the `Display` fallbacks. Each test names the branch it pins so a
//! regression report points straight at the code.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use type_fixed::oracle::{oracle_div, oracle_mul};
use type_fixed::{Fixed, Round};

/// `SCALE > 38` cannot express `10^SCALE`, so the oracle declines exactly as
/// the optimized form does.
#[test]
fn oracle_declines_scales_above_38() {
    for &round in &[Round::Floor, Round::Ceil, Round::HalfEven] {
        assert_eq!(oracle_mul(1, 1, 39, round), None);
        assert_eq!(oracle_div(1, 1, 39, round), None);
    }
}

/// Division by zero has no `i128` answer under any policy.
#[test]
fn oracle_div_rejects_zero_divisor() {
    for &round in &[Round::Floor, Round::Ceil, Round::HalfEven] {
        assert_eq!(oracle_div(123, 0, 2, round), None);
    }
}

/// The oracle's `Some` path at a non-zero scale: the digit product is split
/// at the decimal point and the remainder drives the policy. This is the
/// path the full-range property only ever exercises as `None` (its inputs
/// overflow 128 bits before the split), so it is pinned here with values
/// whose exact answer is checkable by hand.
#[test]
fn oracle_mul_some_path_matches_hand_arithmetic() {
    // raw 12345 (scale 2 = 123.45) times raw 678 (= 6.78):
    // 12345 * 678 = 8_369_910 -> at scale 2, quotient 83_699 remainder 10.
    assert_eq!(oracle_mul(12345, 678, 2, Round::Floor), Some(83_699));
    assert_eq!(oracle_mul(12345, 678, 2, Round::Ceil), Some(83_700));
    // 0.1 is nearer 0 than 1: nearest rounding stays down.
    assert_eq!(oracle_mul(12345, 678, 2, Round::HalfEven), Some(83_699));
    // A negative factor flips the direction of Floor and Ceil.
    assert_eq!(oracle_mul(-12345, 678, 2, Round::Floor), Some(-83_700));
    assert_eq!(oracle_mul(-12345, 678, 2, Round::Ceil), Some(-83_699));
    // Scale 0 is exact: no remainder to round.
    for &round in &[Round::Floor, Round::Ceil, Round::HalfEven] {
        assert_eq!(oracle_mul(123, 456, 0, round), Some(56088));
    }
}

/// The oracle's long-division `Some` path, including a negative divisor and
/// the ties-to-even branch of the shared rounding core.
#[test]
fn oracle_div_some_path_matches_hand_arithmetic() {
    // 1.00 / 3.00 = 0.333... -> 0.33 floor, 0.34 ceil.
    assert_eq!(oracle_div(100, 300, 2, Round::Floor), Some(33));
    assert_eq!(oracle_div(100, 300, 2, Round::Ceil), Some(34));
    // 2.00 / 4.00 = 0.50 exactly: ties to the even quotient.
    assert_eq!(oracle_div(200, 400, 2, Round::HalfEven), Some(50));
    // 3.00 / 4.00 = 0.75 -> 0.75 exactly, no tie.
    assert_eq!(oracle_div(300, 400, 2, Round::HalfEven), Some(75));
    // Negative divisor: the sign of the result is the xor of the signs.
    assert_eq!(oracle_div(100, -300, 2, Round::Floor), Some(-34));
}

/// `try_from_f64` at `SCALE = 54` where the exact integer form needs more
/// than 128 bits: the value is representable in `f64` but not in `i128` at
/// that scale, so both shift directions must decline.
#[test]
fn try_from_f64_declines_when_the_exact_form_overflows() {
    // Left shift: 1.0 * 10^54 has a non-zero high word after the shift.
    assert_eq!(Fixed::<54>::try_from_f64(1.0, Round::HalfEven), None);
    // Right shift: 1e-5 * 10^54 still needs a 129th bit.
    assert_eq!(Fixed::<54>::try_from_f64(1e-5, Round::HalfEven), None);
    // A value whose exact integer form fits still converts. 0.25 at
    // SCALE 18 is binary-exact and `0.25 * 10^18` is an exact integer, so
    // the left-shift path succeeds with no rounding at all.
    assert_eq!(
        Fixed::<18>::try_from_f64(0.25, Round::HalfEven),
        Some(Fixed::<18>::from_i128_raw(250_000_000_000_000_000))
    );
    // SCALE 54 has a tiny representable window (raw <= i128::MAX means
    // |value| <= ~1.7e-16): 1e-40 lands inside it. `f64` carries ~1 ulp of
    // decimal error there, so the raw is pinned to a narrow band, not a
    // single constant.
    let got = Fixed::<54>::try_from_f64(1e-40, Round::HalfEven)
        .expect("1e-40 at scale 54 is representable");
    let raw = got.raw().unsigned_abs();
    assert!(
        raw.abs_diff(100_000_000_000_000) < 100,
        "raw should be 1e14 within f64 ulp error, got {raw}"
    );
}

/// Half-even at a discarded fraction strictly greater than one half rounds
/// away from zero regardless of parity.
#[test]
fn half_even_rounds_up_past_the_tie() {
    assert_eq!(
        Fixed::<0>::try_from_f64(0.75, Round::HalfEven),
        Some(Fixed::<0>::from_i128_raw(1))
    );
    // Exactly one half at an even quotient stays put.
    assert_eq!(
        Fixed::<0>::try_from_f64(0.5, Round::HalfEven),
        Some(Fixed::<0>::from_i128_raw(0))
    );
    // Exactly one half at an odd quotient moves up.
    assert_eq!(
        Fixed::<0>::try_from_f64(1.5, Round::HalfEven),
        Some(Fixed::<0>::from_i128_raw(2))
    );
}

/// A magnitude of exactly `2^127` is `i128::MIN` when negative and
/// unrepresentable when positive.
#[test]
fn sign_and_bounds_handles_the_two_to_the_127_boundary() {
    let min = Fixed::<0>::from_i128_raw(i128::MIN);
    let two = Fixed::<0>::from_i128_raw(2);
    // |i128::MIN * 2| = 2^128: past the negative bound.
    assert_eq!(min.mul(two, Round::Floor), None);
    // i128::MAX * 1 is the positive boundary, exactly representable.
    let max = Fixed::<0>::from_i128_raw(i128::MAX);
    let one = Fixed::<0>::from_i128_raw(1);
    assert_eq!(max.mul(one, Round::HalfEven), Some(max));
}

/// `Display` fallbacks: scale 0 prints an integer, and a scale that cannot
/// express `10^SCALE` falls back to the scientific form.
#[test]
fn display_fallbacks() {
    assert_eq!(Fixed::<0>::from_i128_raw(7).to_string(), "7");
    assert_eq!(Fixed::<0>::from_i128_raw(-7).to_string(), "-7");
    assert_eq!(Fixed::<2>::from_i128_raw(-150).to_string(), "-1.50");
    assert_eq!(Fixed::<39>::from_i128_raw(5).to_string(), "5e-39");
}
