//! Differential properties: optimized forms vs the forever-oracle, plus
//! independent integer-arithmetic references computed inside this file.

#![forbid(unsafe_code)]
// Tests are not hot paths: they bridge integer/float strategies and are
// allowed to panic on failure. The lib target keeps every deny.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use core::cmp::Ordering;
use proptest::prelude::*;
use type_fixed::oracle::{oracle_div, oracle_mul};
use type_fixed::{Fixed, Round};

const POLICIES: [Round; 3] = [Round::Floor, Round::Ceil, Round::HalfEven];

/// Independent floor-quotient reference (positive divisor): `div_euclid`
/// gives `q = floor(num/den)` and `r in [0, den)`, a third formulation
/// distinct from the lib's magnitude-then-sign mapping and the oracle's digits.
fn round_div_ref(num: i128, den: i128, round: Round) -> i128 {
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    match round {
        Round::Floor => q,
        Round::Ceil => {
            if r == 0 {
                q
            } else {
                q + 1
            }
        }
        Round::HalfEven => {
            let twice = 2 * r;
            if twice > den || (twice == den && q.rem_euclid(2) == 1) {
                q + 1
            } else {
                q
            }
        }
    }
}

/// Test-local independent 256-bit unsigned arithmetic for full-range
/// bound verification (deliberately not shared with `type_fixed::bits`).
#[derive(Clone, Copy)]
struct U256 {
    hi: u128,
    lo: u128,
}

fn widen_u256(a: u128, b: u128) -> U256 {
    let mask = (1u128 << 64) - 1;
    let (a1, a0) = ((a >> 64) as u64, a as u64);
    let (b1, b0) = ((b >> 64) as u64, b as u64);
    let a0b0 = u128::from(a0) * u128::from(b0);
    let a0b1 = u128::from(a0) * u128::from(b1);
    let a1b0 = u128::from(a1) * u128::from(b0);
    let a1b1 = u128::from(a1) * u128::from(b1);
    let mid = (a0b0 >> 64) + (a0b1 & mask) + (a1b0 & mask);
    U256 {
        hi: a1b1 + (a0b1 >> 64) + (a1b0 >> 64) + (mid >> 64),
        lo: (a0b0 & mask) | ((mid & mask) << 64),
    }
}

fn cmp_u256(x: U256, y: U256) -> Ordering {
    (x.hi, x.lo).cmp(&(y.hi, y.lo))
}

/// x - y, requires x >= y
fn sub_u256(x: U256, y: U256) -> U256 {
    let (lo, borrow) = x.lo.overflowing_sub(y.lo);
    U256 {
        hi: x.hi - y.hi - u128::from(borrow),
        lo,
    }
}

/// Penny-safety bound check. `num/den` is the exact rational magnitude
/// (`negative` = sign of the exact value) and `lhs = |result_raw| * den`.
/// The signed error `(exact - result) * den` must be: `Floor` in
/// `[0, den)` (never below exact by more than one ulp), `Ceil` symmetric,
/// `HalfEven` in `[-den/2, den/2]`; all three strictly within one ulp.
fn assert_penny_bound(num: U256, lhs: U256, den: u128, round: Round, negative: bool) {
    let abs_diff = if cmp_u256(num, lhs) == Ordering::Less {
        sub_u256(lhs, num)
    } else {
        sub_u256(num, lhs)
    };
    match round {
        Round::Floor => {
            // toward -inf: exact - result >= 0
            let signed = if negative {
                sub_u256(lhs, num)
            } else {
                sub_u256(num, lhs)
            };
            assert!(signed.hi == 0 && signed.lo < den, "floor off by >= 1 ulp");
        }
        Round::Ceil => {
            // toward +inf: result - exact >= 0
            let signed = if negative {
                sub_u256(num, lhs)
            } else {
                sub_u256(lhs, num)
            };
            assert!(signed.hi == 0 && signed.lo < den, "ceil off by >= 1 ulp");
        }
        Round::HalfEven => {
            assert!(
                abs_diff.hi == 0 && abs_diff.lo <= den / 2,
                "half-even off by > 1/2 ulp"
            );
        }
    }
    // the stated penny property for every policy: never below the exact
    // quotient by more than one ulp-of-scale (here: strictly < 1 ulp both ways)
    assert!(
        abs_diff.hi == 0 && abs_diff.lo < den,
        "off by >= 1 ulp of scale"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// add/sub are exact checked i128 ops: bit-for-bit vs the i128 oracle.
    #[test]
    fn add_sub_exact_vs_i128_oracle(a in any::<i128>(), b in any::<i128>()) {
        let fa = Fixed::<18>::from_i128_raw(a);
        let fb = Fixed::<18>::from_i128_raw(b);
        prop_assert_eq!(fa.add(fb), a.checked_add(b).map(Fixed::<18>::from_i128_raw));
        prop_assert_eq!(fa.sub(fb), a.checked_sub(b).map(Fixed::<18>::from_i128_raw));
    }

    /// mul/div match the independent div_euclid reference bit-for-bit and
    /// satisfy the penny bound on ranges where i128 exact math fits.
    #[test]
    fn mul_div_match_ref_within_one_ulp_s2(
        a in -(2i128.pow(62))..=2i128.pow(62),
        b_abs in 1i128..=2i128.pow(62),
        b_neg in proptest::bool::ANY,
    ) {
        let b = if b_neg { -b_abs } else { b_abs };
        check_within_one_ulp::<2>(a, b);
    }

    /// Same property at scale 9 (different denominator exponent).
    #[test]
    fn mul_div_match_ref_within_one_ulp_s9(
        a in -(2i128.pow(62))..=2i128.pow(62),
        b_abs in 1i128..=2i128.pow(62),
        b_neg in proptest::bool::ANY,
    ) {
        let b = if b_neg { -b_abs } else { b_abs };
        check_within_one_ulp::<9>(a, b);
    }

    /// Full-range mul/div agree bit-for-bit with the decimal-digit oracle
    /// under every policy, including all None cases (i128::MIN extremes
    /// included by the strategy).
    #[test]
    fn mul_div_full_range_matches_oracle(a in any::<i128>(), b in any::<i128>()) {
        for &round in &POLICIES {
            prop_assert_eq!(
                Fixed::<2>::from_i128_raw(a).mul(Fixed::<2>::from_i128_raw(b), round),
                oracle_mul(a, b, 2, round).map(Fixed::<2>::from_i128_raw),
                "mul s=2 round={:?}", round
            );
            prop_assert_eq!(
                Fixed::<2>::from_i128_raw(a).div(Fixed::<2>::from_i128_raw(b), round),
                oracle_div(a, b, 2, round).map(Fixed::<2>::from_i128_raw),
                "div s=2 round={:?}", round
            );
            prop_assert_eq!(
                Fixed::<18>::from_i128_raw(a).mul(Fixed::<18>::from_i128_raw(b), round),
                oracle_mul(a, b, 18, round).map(Fixed::<18>::from_i128_raw),
                "mul s=18 round={:?}", round
            );
            prop_assert_eq!(
                Fixed::<18>::from_i128_raw(a).div(Fixed::<18>::from_i128_raw(b), round),
                oracle_div(a, b, 18, round).map(Fixed::<18>::from_i128_raw),
                "div s=18 round={:?}", round
            );
        }
    }

    /// Full-range penny bounds verified with independent 256-bit math:
    /// every Some result is within the policy bound of the exact rational.
    #[test]
    fn overflow_results_respect_penny_bounds(a in any::<i128>(), b_raw in any::<i128>()) {
        let b = if b_raw == 0 { 1 } else { b_raw };
        let negative = (a < 0) ^ (b < 0);
        let pow10 = 10u128.pow(18);
        let den_mul = pow10;
        let den_div = b.unsigned_abs();
        for &round in &POLICIES {
            if let Some(r) = Fixed::<18>::from_i128_raw(a).mul(Fixed::<18>::from_i128_raw(b), round) {
                let num = widen_u256(a.unsigned_abs(), b.unsigned_abs());
                let lhs = widen_u256(r.raw().unsigned_abs(), den_mul);
                assert_penny_bound(num, lhs, den_mul, round, negative);
            }
            if let Some(r) = Fixed::<18>::from_i128_raw(a).div(Fixed::<18>::from_i128_raw(b), round) {
                let num = widen_u256(a.unsigned_abs(), pow10);
                let lhs = widen_u256(r.raw().unsigned_abs(), den_div);
                assert_penny_bound(num, lhs, den_div, round, negative);
            }
        }
    }

    /// Display round-trips through from_parts for representable magnitudes.
    #[test]
    fn display_round_trips_through_from_parts(raw in -(10i128.pow(20))..=10i128.pow(20)) {
        let checks: [fn(i128); 2] = [check_display::<2>, check_display::<6>];
        for check in checks {
            check(raw);
        }
    }

    /// Overflow and invalid construction return None, never wrap: extreme
    /// raws are inside the strategy space above; here the negation edges.
    #[test]
    fn edges_return_none_or_exact(a in any::<i128>(), b in any::<i128>()) {
        // div by zero is None under every policy
        for &round in &POLICIES {
            prop_assert_eq!(Fixed::<9>::from_i128_raw(a).div(Fixed::<9>::from_i128_raw(0), round), None);
            // add/sub extremes agree with checked ops (i128::MIN included)
            prop_assert_eq!(
                Fixed::<9>::from_i128_raw(i128::MIN).add(Fixed::<9>::from_i128_raw(a)).map(Fixed::raw),
                i128::MIN.checked_add(a)
            );
            prop_assert_eq!(
                Fixed::<9>::from_i128_raw(a).mul(Fixed::<9>::from_i128_raw(b), round).map(Fixed::raw),
                oracle_mul(a, b, 9, round)
            );
        }
    }
}

fn check_within_one_ulp<const S: u32>(a: i128, b: i128) {
    let den = 10u128.pow(S);
    for &round in &POLICIES {
        let fa = Fixed::<S>::from_i128_raw(a);
        let fb = Fixed::<S>::from_i128_raw(b);
        // mul: exact rational num/den with num = a*b, den = 10^S (fits i128 here)
        let got = fa.mul(fb, round);
        let num = a * b;
        let expected = round_div_ref(num, i128::try_from(den).unwrap(), round);
        assert_eq!(
            got,
            Some(Fixed::<S>::from_i128_raw(expected)),
            "mul s={S} round={round:?}"
        );
        assert_penny_bound(
            widen_u256(a.unsigned_abs(), b.unsigned_abs()),
            widen_u256(expected.unsigned_abs(), den),
            den,
            round,
            (a < 0) ^ (b < 0),
        );
        // div: exact rational num/b_raw with num = a * 10^S (fits i128 here);
        // fold b's sign into num so the reference divisor stays positive
        let got = fa.div(fb, round);
        let num = a * i128::try_from(den).unwrap();
        let expected = round_div_ref(
            if b < 0 { -num } else { num },
            i128::try_from(b.unsigned_abs()).unwrap(),
            round,
        );
        assert_eq!(
            got,
            Some(Fixed::<S>::from_i128_raw(expected)),
            "div s={S} round={round:?}"
        );
        assert_penny_bound(
            widen_u256(a.unsigned_abs(), den),
            widen_u256(expected.unsigned_abs(), b.unsigned_abs()),
            b.unsigned_abs(),
            round,
            (a < 0) ^ (b < 0),
        );
    }
}

fn check_display<const S: u32>(raw: i128) {
    let f = Fixed::<S>::from_i128_raw(raw);
    let text = f.to_string();
    let (int_part, frac_part) = text.split_once('.').expect("Display emits a decimal point");
    assert_eq!(
        frac_part.len(),
        usize::try_from(S).unwrap(),
        "exactly S fraction digits"
    );
    let int: i64 = int_part
        .parse()
        .expect("integer part fits i64 by strategy bound");
    let rebuilt = Fixed::<S>::from_parts(int, frac_part).expect("round-trip is representable");
    assert_eq!(rebuilt, f, "display round-trips");
    assert_eq!(rebuilt.raw(), raw);
}

/// `HalfEven` vs banker's rounding on a sampled grid of exact literals;
/// every expectation below is computed by hand integer arithmetic and
/// cross-checked against Python's `decimal.ROUND_HALF_EVEN` semantics.
#[test]
fn half_even_matches_bankers_grid() {
    // div ties: 0.125 -> 0.12, 0.375 -> 0.38 (ties to even)
    assert_eq!(div_raw::<2>(1, 8, Round::HalfEven), Some(12));
    assert_eq!(div_raw::<2>(3, 8, Round::HalfEven), Some(38));
    assert_eq!(div_raw::<2>(-3, 8, Round::HalfEven), Some(-38));
    // exact 1/3: all policies agree on 33 (remainder 1 < 1.5)
    assert_eq!(div_raw::<2>(1, 3, Round::HalfEven), Some(33));
    assert_eq!(div_raw::<2>(1, 3, Round::Floor), Some(33));
    assert_eq!(div_raw::<2>(1, 3, Round::Ceil), Some(34));
    // floor/ceil directions on negatives: floor(-0.125) = -0.13
    assert_eq!(div_raw::<2>(-1, 8, Round::Floor), Some(-13));
    assert_eq!(div_raw::<2>(-1, 8, Round::Ceil), Some(-12));
    // mul ties: 2.50 * 1.01 = 2.525 -> 2.52 (252 even); ceil = 2.53
    assert_eq!(mul_raw::<2>(250, 101, Round::HalfEven), Some(252));
    assert_eq!(mul_raw::<2>(-250, 101, Round::HalfEven), Some(-252));
    assert_eq!(mul_raw::<2>(250, 101, Round::Ceil), Some(253));
    assert_eq!(mul_raw::<2>(-250, 101, Round::Floor), Some(-253));
    // one-place tie: 0.5 * 0.1 = 0.05 -> 0.0 under half-even
    assert_eq!(mul_raw::<1>(5, 1, Round::HalfEven), Some(0));
    assert_eq!(mul_raw::<1>(5, 1, Round::Ceil), Some(1));
    // exact products round identically under every policy
    assert_eq!(mul_raw::<2>(150, 150, Round::HalfEven), Some(225));
    // i128::MIN magnitude edge: mul(+10^2, i128::MIN) = -2^127 = i128::MIN
    let min_edge =
        Fixed::<2>::from_i128_raw(100).mul(Fixed::<2>::from_i128_raw(i128::MIN), Round::HalfEven);
    assert_eq!(min_edge.map(Fixed::raw), Some(i128::MIN));
    // mirrored sign overflows: +2^127 exceeds i128::MAX -> None, never wraps
    assert_eq!(
        Fixed::<2>::from_i128_raw(-100).mul(Fixed::<2>::from_i128_raw(i128::MIN), Round::HalfEven),
        None
    );
    // reciprocal edge: i128::MIN / -1 overflows -> None, never wraps
    assert_eq!(
        Fixed::<2>::from_i128_raw(i128::MIN).div(Fixed::<2>::from_i128_raw(-1), Round::HalfEven),
        None
    );
}

fn mul_raw<const S: u32>(a: i128, b: i128, round: Round) -> Option<i128> {
    Fixed::<S>::from_i128_raw(a)
        .mul(Fixed::<S>::from_i128_raw(b), round)
        .map(Fixed::raw)
}

fn div_raw<const S: u32>(a: i128, b: i128, round: Round) -> Option<i128> {
    Fixed::<S>::from_i128_raw(a)
        .div(Fixed::<S>::from_i128_raw(b), round)
        .map(Fixed::raw)
}

/// `try_from_f64` on a sampled grid; expectations computed from the exact
/// binary rational (m * 2^e) with integer arithmetic, not floats.
#[test]
fn try_from_f64_matches_exact_decomposition() {
    use type_fixed::Fixed as F;
    // 0.1 is above the tie at any reasonable scale (exact expansion ends
    // ...0005551): *100 = 10.000...0555 -> down -> 10
    assert_eq!(
        F::<2>::try_from_f64(0.1, Round::HalfEven).map(Fixed::raw),
        Some(10)
    );
    // famous case: 2.675 stores 2.67499999999999982236... -> 267, not 268
    assert_eq!(
        F::<2>::try_from_f64(2.675, Round::HalfEven).map(Fixed::raw),
        Some(267)
    );
    assert_eq!(
        F::<2>::try_from_f64(-2.675, Round::HalfEven).map(Fixed::raw),
        Some(-267)
    );
    // exact ties on binary fractions: 0.125 * 100 = 12.5 -> 12 (even);
    // 0.375 * 100 = 37.5 -> 38 (even)
    assert_eq!(
        F::<2>::try_from_f64(0.125, Round::HalfEven).map(Fixed::raw),
        Some(12)
    );
    assert_eq!(
        F::<2>::try_from_f64(0.375, Round::HalfEven).map(Fixed::raw),
        Some(38)
    );
    assert_eq!(
        F::<2>::try_from_f64(-0.375, Round::HalfEven).map(Fixed::raw),
        Some(-38)
    );
    // floor/ceil directions around a tie: 0.125 -> 0.12 floor, 0.13 ceil
    assert_eq!(
        F::<2>::try_from_f64(0.125, Round::Floor).map(Fixed::raw),
        Some(12)
    );
    assert_eq!(
        F::<2>::try_from_f64(0.125, Round::Ceil).map(Fixed::raw),
        Some(13)
    );
    assert_eq!(
        F::<2>::try_from_f64(-0.125, Round::Floor).map(Fixed::raw),
        Some(-13)
    );
    assert_eq!(
        F::<2>::try_from_f64(-0.125, Round::Ceil).map(Fixed::raw),
        Some(-12)
    );
    // exact integers pass through under every policy
    assert_eq!(
        F::<2>::try_from_f64(2.0f64.powi(80), Round::HalfEven).map(Fixed::raw),
        Some(120_892_581_961_462_917_470_617_600)
    );
    // zeros, including negative zero, collapse to raw 0
    assert_eq!(
        F::<2>::try_from_f64(0.0, Round::HalfEven).map(Fixed::raw),
        Some(0)
    );
    assert_eq!(
        F::<2>::try_from_f64(-0.0, Round::HalfEven).map(Fixed::raw),
        Some(0)
    );
    // tiny magnitudes: HalfEven floors them to zero, Ceil lifts to 1 ulp
    assert_eq!(
        F::<2>::try_from_f64(f64::MIN_POSITIVE, Round::HalfEven).map(Fixed::raw),
        Some(0)
    );
    assert_eq!(
        F::<2>::try_from_f64(5e-324, Round::HalfEven).map(Fixed::raw),
        Some(0)
    );
    assert_eq!(
        F::<2>::try_from_f64(f64::MIN_POSITIVE, Round::Ceil).map(Fixed::raw),
        Some(1)
    );
    assert_eq!(
        F::<2>::try_from_f64(-5e-324, Round::Floor).map(Fixed::raw),
        Some(-1)
    );
    // non-finite and unrepresentable -> None
    assert_eq!(F::<2>::try_from_f64(f64::NAN, Round::HalfEven), None);
    assert_eq!(F::<2>::try_from_f64(f64::INFINITY, Round::HalfEven), None);
    assert_eq!(
        F::<2>::try_from_f64(f64::NEG_INFINITY, Round::HalfEven),
        None
    );
    assert_eq!(F::<2>::try_from_f64(1e300, Round::Floor), None);
    assert_eq!(F::<2>::try_from_f64(-1e300, Round::HalfEven), None);
}

/// `from_parts` construction edges: rejection and exactness.
#[test]
fn from_parts_rejects_and_parses_exactly() {
    assert_eq!(Fixed::<3>::from_parts(1, "005").map(Fixed::raw), Some(1005));
    assert_eq!(
        Fixed::<3>::from_parts(-2, "50").map(Fixed::raw),
        Some(-2050)
    );
    assert_eq!(Fixed::<3>::from_parts(1, "").map(Fixed::raw), Some(1000));
    // too many fraction digits
    assert_eq!(Fixed::<1>::from_parts(1, "12"), None);
    // non-digit bytes
    assert_eq!(Fixed::<2>::from_parts(1, "1a"), None);
    assert_eq!(Fixed::<2>::from_parts(1, "-1"), None);
    // int overflow past i128: i64::MIN * 10^20 exceeds i128::MAX
    assert_eq!(Fixed::<20>::from_parts(i64::MIN, ""), None);
    assert_eq!(Fixed::<20>::from_parts(i64::MAX, "99"), None);
    // scale above 38 cannot express 10^SCALE in i128
    assert_eq!(Fixed::<39>::from_parts(1, ""), None);
    // display literals: exact expansion, no float conversion
    assert_eq!(Fixed::<2>::from_i128_raw(-150).to_string(), "-1.50");
    assert_eq!(Fixed::<4>::from_i128_raw(5).to_string(), "0.0005");
    assert_eq!(Fixed::<2>::from_i128_raw(0).to_string(), "0.00");
}
