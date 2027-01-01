---
id: paper-baselines-llm-rest
title: Run B5's remaining slices and frame and complete B5
status: blocked
depends_on: paper-baselines-results
blocks: paper-scarcity-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run B5's remaining slices and frame and complete B5

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

B5's thirty fits a tool outlast the comparators' first reading, by ADR
[`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)'s
Idle-GPU measurements and Pilot measurements. Its Decision 6 cuts each B5 run into two slices of five holdouts and reads slice `a` of `empty` and
`synthea` first, in [`paper-baselines-results`](paper-baselines-results.md). This unit runs the
rest into the same registered runs. [`paper-scarcity-results`](paper-scarcity-results.md) reuses
their fits.

## Scope

**In.**

- Slice `b` of `b5-great-empty`, `b5-great-synthea`, `b5-realtabformer-empty` and
  `b5-realtabformer-synthea`, and both slices of `b5-great-thin` and `b5-realtabformer-thin`, at
  the tag `paper-baselines-results` ran slice `a` at, each on a Linux machine on aarch64 with an
  NVIDIA GB10, slice `b` on the machine its run's slice `a` ran on, with the same `versions`
  line, since `merge` refuses slices whose lines differ. Each slice holds its run's arms,
  `bko-direct-2` the candidate and the quota rule `expected-size` run-wide (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 6). Each slice is `score` with `--fills` and `--fits`, then `rows`. A slice's fits may
  start once that tag exists, before
  `paper-baselines-results` lands.
- `merge` of each run's two slices into its whole run, then `panel`, `privacy` and `truth` over
  both slices' `rows` stores.
- [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)'s
  Runs, Result and Read against over the whole runs, with status `complete`, each fit's training
  time from its `fits.jsonl` line.
- The pairing of each whole B5 run with the E25 run of its frame, as
  [`paper-baselines-results`](paper-baselines-results.md) pairs B4 and B6, recorded in E25's Runs
  and Result, with a one-line pointer in B5's Result.

**Out.**

- Changing a tool's settings, frames or holdouts. A change is a new named run.

## Acceptance

- B5 is `complete`, each contrast over holdouts 0 to 9 on each of its three frames, with its own
  n and interval, but a run recorded did-not-finish (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 7), whose entry says so.
- Each whole B5 run is paired with its frame's E25 run, failed or not paired, with its reason.
- Every fit has its `fits.jsonl` line, and every slice folder its `rows` store, but a slice
  recorded did-not-finish, which has none.
- `make check` passes.
