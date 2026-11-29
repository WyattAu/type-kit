# AGENTS.md

Primitive types with proofs: fixed-point decimals, total-ordered floats, bounded newtypes. Proof ladder: total-order trichotomy/transitivity and penny-safety invariants are the first Lean targets (roadmap Part 3.1).

## The contract
- Estate roadmap Part 3 (engineering-standards/docs/ROADMAP.md) governs this repo: L0/L1 leaf, tier-A lints, hot path with no panics/allocation/syscalls.
- Every crate ships src/oracle.rs (naive reference, never deleted), proptest differential tests, and an iai bench.
- loom tests for anything lock-free, behind cfg(loom).
- Do not weaken inherited lints; #[allow] needs a one-line justification.
