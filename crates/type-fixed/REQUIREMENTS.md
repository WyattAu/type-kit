# REQUIREMENTS.md — type-fixed

Proof tiers for the fixed-point substrate. The crate's hot-path
contract — no panics, exact checked `i128` math, Option-returning
lossiness — is claimed at three tiers; this file lists the evidence
per tier (A3 acceptance).

## Property tier (property tests, `tests/` + `laws` feature)

Sampled over random inputs in CI (`rust-kit` quality job): rounding
policy parity against a naive oracle, scale invariants, serde
round-trips, Display/from_parts round-trips.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic inputs — the properties property tests can
only sample. Verified with cargo-kani 0.67.0, Lean-free, on
2026-12-03; rerun via `cargo kani` from the crate directory.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Totality: `add`/`sub`/`mul`/`div` never panic | `add_is_checked_raw_addition` (+ unit harness) | VERIFIED (0 of 28 checks failed) |
| P2 | Exactness: `add`/`sub` are raw checked `i128` ops — `Some` iff the raw op fits, raw round-trips | `add_is_checked_raw_addition`, `sub_is_checked_raw_subtraction` | VERIFIED (full `i128` domain) |
| P3 | Unit elements: `mul(x, 1.00) == x`, `div(x, 1.00) == x` on the bounded working domain | `unit_elements_are_exact_identities` | VERIFIED (‖raw‖ < 2⁹⁶, SCALE ≤ 9) |
| P4 | Order preservation: `a < b` ⇒ `a + c < b + c` whenever both are `Some` (monotonicity of money under addition) | `add_preserves_order` | VERIFIED (full `i128` domain) |

## Lean tier

Not claimed. The arithmetic is linear integer reasoning the checked
ops make trivially sound at the Rust level; a Lean statement would
restate `checked_add`'s definition. Claim it only if a cross-crate
money algebra theorem (e.g. allocation sum-to-gross) needs it.
