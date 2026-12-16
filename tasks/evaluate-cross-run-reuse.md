---
id: evaluate-cross-run-reuse
title: Read a fill's panel rows from an earlier run that holds the same bytes
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/cross-run-reuse
---

# Read a fill's panel rows from an earlier run that holds the same bytes

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The comparator runs B4, B5 and B6 hold `none`, `real` and `bko-direct` on E12's and E13's frames,
holdouts and seeds (`FRAMES` in `src/bko/evaluate/runs_comparators.py`), so those arms' fills can
equal E12's and E13's byte for byte, and their per-arm `panel` rows are computed again.
`privacy` rows are contrasts against the run family's reference arm, which is `real` for E12 and
E13 and `bko-direct` for every comparator family (`src/bko/evaluate/reference.py`), so they are
not shared.

**Findings from planning.** Read on 2026-12-16 from `runs_comparators.py`: a generator's B run
holds three shared arms beside one tool, and a `b4-tabpfn-*` run holds the shared arms alone. The
cost share they carry has not been measured, and
[`evaluate-fast-distances`](evaluate-fast-distances.md) shrinks it.

## Scope

**In.**

- A `panel` reading that, for an arm whose inputs equal an earlier run's, copies that run's rows:
  the fill's sha256 recomputed from both runs' stores at read time, the holdout and seed, the test
  split, the model settings, the thread pin and a digest of the reading modules, with a reused
  marker beside the CSV and a log line naming the source run and digests on a hit and the
  differing input on a miss.
- A new ADR under `docs/adr/research/` on when a row may be reused and how a reader traces it.
- The `panel` entries of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) and `AGENTS.md`
  Commands.

**Out.**

- `privacy` rows, which depend on the family's reference arm, and any row whose reading code
  differs between the runs.

## Validation before a run

Required. Measure the remaining gain after `evaluate-fast-distances` lands before starting. Before
a run reads reused rows, recompute one B run's shared-arm `panel` rows in full and compare them
with the reused ones byte for byte, on each machine type that will run it; the PR states which.

## Acceptance

- Tests reuse rows only on equal inputs, miss on each input changed alone, refuse a missing or
  partial source and a source whose store fails its sha256, and log the source and the reason.
- A new ADR under `docs/adr/research/` records the decision; `make check` passes, and the docs
  match.
