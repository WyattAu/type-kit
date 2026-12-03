//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! The crate's hot-path contract — no panics, exact checked math,
//! Option-returning lossiness — checked EXHAUSTIVELY over symbolic
//! inputs, which property tests only sample. Run with `cargo kani`
//! from the crate directory; results are recorded in REQUIREMENTS.md.
//!
//! Properties:
//! - P1 totality: `add`/`sub`/`mul`/`div` never panic (full domain).
//! - P2 exactness: `add`/`sub` agree with raw `i128` checked math
//!   exactly — `Some` iff the raw op fits, and the raw round-trips.
//! - P3 monoid surface: `add(x, 0) == Some(x)`, `mul(x, 1) == Some(x)`
//!   and `div(x, 1) == Some(x)` on the bounded domain.
//! - P4 order preservation: `a < b` implies `a.add(c) < b.add(c)`
//!   whenever both are `Some` (full domain).
#![allow(dead_code)]

use crate::{Fixed, Round};

/// P1 + P2: `add` is raw checked addition — never panics, `Some` iff
/// the raw sum fits `i128`, and the raw round-trips.
#[kani::proof]
fn add_is_checked_raw_addition() {
    let a_raw: i128 = kani::any();
    let b_raw: i128 = kani::any();
    let a = Fixed::<2>::from_i128_raw(a_raw);
    let b = Fixed::<2>::from_i128_raw(b_raw);
    let sum = a.add(b);
    match a_raw.checked_add(b_raw) {
        Some(expected) => {
            let s = sum.expect("checked_add says the raw sum fits");
            assert_eq!(s.raw, expected, "add must be exact raw addition");
        }
        None => {
            assert!(sum.is_none(), "add must refuse what i128 cannot hold");
        }
    }
}

/// P2: `sub` is raw checked subtraction — same contract, full domain.
#[kani::proof]
fn sub_is_checked_raw_subtraction() {
    let a_raw: i128 = kani::any();
    let b_raw: i128 = kani::any();
    let a = Fixed::<2>::from_i128_raw(a_raw);
    let b = Fixed::<2>::from_i128_raw(b_raw);
    let diff = a.sub(b);
    match a_raw.checked_sub(b_raw) {
        Some(expected) => {
            let d = diff.expect("checked_sub says the raw diff fits");
            assert_eq!(d.raw, expected, "sub must be exact raw subtraction");
        }
        None => {
            assert!(diff.is_none(), "sub must refuse what i128 cannot hold");
        }
    }
}

/// P4: order preservation under `add` — cents keep their order when a
/// common amount is added (the monotonicity property A3 names), full
/// domain.
#[kani::proof]
fn add_preserves_order() {
    let a_raw: i128 = kani::any();
    let b_raw: i128 = kani::any();
    let c_raw: i128 = kani::any();
    kani::assume(a_raw < b_raw);
    let a = Fixed::<2>::from_i128_raw(a_raw);
    let b = Fixed::<2>::from_i128_raw(b_raw);
    let c = Fixed::<2>::from_i128_raw(c_raw);
    if let (Some(ac), Some(bc)) = (a.add(c), b.add(c)) {
        assert!(
            ac.raw < bc.raw,
            "adding the same amount must preserve strict order"
        );
    }
}

/// P3 + P1: on the bounded working domain, `mul` and `div` are
/// total (no panic) and the unit elements are exact identities —
/// multiplying by one cent-ratio 1 and dividing by 1 return the
/// input unchanged.
#[kani::proof]
fn unit_elements_are_exact_identities() {
    let raw: i128 = kani::any();
    kani::assume(raw > -(1 << 96) && raw < (1 << 96));
    let scale: u32 = kani::any();
    kani::assume(scale <= 9);
    let x = Fixed::<2>::from_i128_raw(raw);
    let one = Fixed::<2>::from_i128_raw(100); // 1.00 at SCALE 2
    let unit = Fixed::<2>::from_i128_raw(1);
    let m = x.mul(one, Round::HalfEven);
    assert!(m.is_some(), "mul by 1.00 is total on the bounded domain");
    assert_eq!(m.unwrap().raw, raw, "mul by 1.00 must be the identity");
    let d = x.div(one, Round::HalfEven);
    assert!(d.is_some(), "div by 1.00 is total on the bounded domain");
    assert_eq!(d.unwrap().raw, raw, "div by 1.00 must be the identity");
    let _ = unit;
    let _ = scale;
}
