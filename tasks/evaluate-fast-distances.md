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
the `privacy` reading's distance, NNDR and membership attack (`bko.evaluate.membership`), on one
thread. `arm_measures` also walks the same training by added distance matrix twice, once through
`exposure` and again inside `distances_and_nndr`, and `match_scores`
(`src/bko/evaluate/donor_attacks.py`) loops where a matrix product would do.

**Findings from planning.** Profiled with cProfile on 2026-12-16 at commit `0e3bace`, on holdout 0
of `e19-thina` (13 arms) and of `e18-halfa` (`real` and `bko-direct`), from stores read in place:
the kernel took 74 to 75 % of a `privacy` holdout and `match_scores` 18 to 19 %. A reference
rewrite run by monkeypatching gave `e19-thina` holdout 0's `privacy` rows in 69.5 s on one thread
and 29.7 s on four, against 172.7 s, each equal byte for byte to that holdout's rows of
`runs/e19-68/privacy.csv`. The timestamps of `runs/e18-31-rows/scores.log` put most of an E18
`rows` holdout in the same kernel.

## Scope

**In.**

- One pass of the kernel that yields what its callers read: the two smallest distances of each
  added row over the training rows, for NNDR (`nearest_two`), and the smallest of each training
  row, for exposure, with the current handling of a missing value, of an all-missing row and of a
  zero span. It works in place, skips the missing-value mask for a column only when neither side
  of it holds a missing value, and keeps the column order and the per-element addition order, so
  every distance keeps its bytes. Block sizes are chosen by a timing.
- `arm_measures` reading the training distances once for both membership and NNDR.
- Threads over row blocks, with no buffer shared between them. The kernel calls no BLAS or OpenMP,
  so the readings' `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1` pin, which guards the
  classifiers' sums (ADR
  [`research/diabetes-subgroup-removal-design`](../docs/adr/research/diabetes-subgroup-removal-design.md)),
  stays as it is. The thread count is one setting, default 1 under the gate, logged once per call
  with the block size on a line of its own, outside the `data`, `versions` and `experiment` lines
  that `merge` compares.
- `match_scores` as a one-hot float32 matrix product, in chunks whose memory stays within today's
  records by added array, keeping NaN equal to NaN as `factorize(use_na_sentinel=False)` does and
  casting the result back to int64. Sums of 0 and 1 are exact in float32 while the group count
  stays far below 2^24. The product calls BLAS, so the thread pin bounds it.
- The `privacy`, `rows` and `score` entries of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md)
  and `AGENTS.md` Commands, for the thread setting.

**Out.**

- Adding the coded columns' mismatches as one integer, which rounds differently and so changes
  bytes.
- A tree index: the distance is mixed and capped, so a KD-tree does not apply.

## Validation before a run

Required before a big run reads with it. The gate's frozen oracle and golden fixture prove the bytes
on fixtures; then rerun one whole holdout of a recorded run's `privacy` and `rows` readings at the
branch and compare the CSV rows by sha256 with the recorded ones, and on a Linux GB10 machine as
well before its readings run there. The PR states which run and holdout.

## Acceptance

- The current kernel and `match_scores`, copied frozen into `tests/` as the oracle, agree with the
  new ones on the `tobytes()` of every output, over fixed cases: a column missing on one side
  only, all-missing on both sides, a zero span, one missing value, missing codes, one column, one
  row, duplicate rows, three or more columns of differing magnitudes, values near the cap, and a
  wide joint-code group; at block sizes 1, `n - 1`, `n` and above `n`; and at 1, 2 and more
  threads than blocks, each repeated to catch a race.
- A test through `distances_and_nndr`, `arm_measures` and `exposure` at a small block size and
  several threads, and a test that `arm_measures` calls the kernel once.
- A golden fixture under `tests/`, the `privacy` CSV rows the current code writes for a small
  frame, equals the new code's rows byte for byte.
- `make check` passes, and the docs match.
