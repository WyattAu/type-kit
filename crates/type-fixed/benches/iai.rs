//! Deterministic instruction-count benchmarks (ADR-0022): iai gates
//! regressions, criterion-style wall clock does not.
// the group macro generates undocumented pub items; bench target only
#![allow(missing_docs)]

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use type_fixed::{Fixed, Round};

/// Wide-magnitude pair whose product crosses the rounding threshold at
/// scale 18. Deterministic constants, no RNG.
fn mul_pair() -> (i128, i128) {
    (7_205_759_403_792_793, 1_000_000_003)
}

/// Pair whose exact quotient has a nonzero remainder, forcing a rounding
/// decision. Deterministic constants, no RNG.
fn div_pair() -> (i128, i128) {
    (123_456_789_012_345_678, 987_654_321)
}

/// Mixed-sign pair that stays in range for add. Deterministic constants.
fn add_pair() -> (i128, i128) {
    (9_007_199_254_740_991, -1_000_000_007)
}

#[library_benchmark]
#[benches::fixed(mul_pair())]
fn bench_mul(pair: (i128, i128)) -> Option<Fixed<18>> {
    let (a, b) = pair;
    Fixed::<18>::from_i128_raw(black_box(a))
        .mul(Fixed::<18>::from_i128_raw(black_box(b)), Round::HalfEven)
}

#[library_benchmark]
#[benches::fixed(div_pair())]
fn bench_div(pair: (i128, i128)) -> Option<Fixed<18>> {
    let (a, b) = pair;
    Fixed::<18>::from_i128_raw(black_box(a))
        .div(Fixed::<18>::from_i128_raw(black_box(b)), Round::HalfEven)
}

#[library_benchmark]
#[benches::fixed(add_pair())]
fn bench_add(pair: (i128, i128)) -> Option<Fixed<18>> {
    let (a, b) = pair;
    Fixed::<18>::from_i128_raw(black_box(a)).add(Fixed::<18>::from_i128_raw(black_box(b)))
}

library_benchmark_group!(
    name = bench_fixed_ops;
    benchmarks = bench_mul, bench_div, bench_add
);
main!(library_benchmark_groups = bench_fixed_ops);
