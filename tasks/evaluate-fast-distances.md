---
id: evaluate-fast-distances
title: Compute the record distances and donor matches in one exact pass
status: ready
depends_on: --
blocks: evaluate-parallel-privacy
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Compute the record distances and donor matches in one exact pass

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The record-distance kernel, `_blocks` in `src/bko/evaluate/privacy.py`, drives distance to
closest record in `score`, `rows` and `panel` (`bko.evaluate.run_scores`, `bko.evaluate.run`) and
the `privacy` reading's distance, NNDR and membership attack (`bko.evaluate.membership`). A
profile of `privacy` puts most of each holdout in that kernel and most of the rest in
`match_scores` (`src/bko/evaluate/donor_attacks.py`), and `arm_measures` walks the same training
by added distance matrix twice, once through `exposure` and again inside `distances_and_nndr`.
Every reading of every upcoming run pays for it on one thread.

## Scope

**In.**

- One pass of the kernel that yields both the row minima and the column minima, working in
  place, skipping the missing-value mask for a column with no missing value, with block sizes
  chosen by measurement, and the same column order and per-element addition order, so every
  distance keeps its bytes.
- `arm_measures` reading the training distances once for both membership and NNDR.
- Threads over row blocks, whose minima do not depend on order. The kernel calls no BLAS or
  OpenMP, so the readings' `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1` pin, which guards the
  classifiers' sums (ADR
  [`research/diabetes-subgroup-removal-design`](../docs/adr/research/diabetes-subgroup-removal-design.md)),
  stays as it is. The thread count is one setting with a measured default.
- `match_scores` as a one-hot float32 matrix product: sums of 0 and 1 up to the group count are
  exact in any order.

**Out.**

- Adding the coded columns' mismatches as one integer, which rounds differently and so changes
  bytes.
- A tree index: the distance is mixed and capped, so a KD-tree does not apply.

## Acceptance

- A property test compares the new kernel and `match_scores` with the current ones, kept as the
  test's oracle, on random frames with missing values, constant columns and ties, at one and
  several threads, and finds no differing byte.
- One whole holdout of a recorded run's `privacy` and `rows` readings, rerun at the branch,
  equals its recorded CSV rows byte for byte; the PR states which run and holdout.
- `tests/test_evaluate_privacy.py` and the membership and donor-attack tests pass unchanged.
- `make check` passes.
