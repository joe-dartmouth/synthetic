---
id: paper-baselines-llm-rest
title: Run B5's remaining slices and frame and complete B5
status: ready
depends_on: --
blocks: paper-scarcity-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run B5's remaining slices and frame and complete B5

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
is `running`: its Runs cell holds the complete slices with their interim figures and names the
slices that are not. ADR
[`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md),
Decision 6, cuts each run into two slices of five holdouts. This unit finishes the same registered
runs, merges them and reads them whole. [`paper-scarcity-results`](paper-scarcity-results.md) reuses
their fits.

## Scope

**In.**

- The slices B5's Runs cell names as fitting or not started: slice `b` of `b5-great-empty` and both
  slices of `b5-great-thin` and `b5-realtabformer-thin`, at the commit that cell gives for the
  complete slices, each on a Linux machine on aarch64 with an NVIDIA GB10, slice `b` on the
  machine its run's slice `a` ran on, with the same `versions` line, since `merge` refuses slices
  whose lines differ. Each slice holds its run's arms,
  `bko-direct-2` the candidate and the quota rule `expected-size` run-wide (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 6). Each slice is `score` with `--fills` and `--fits`, then `rows`.
- `merge` of each run's two slices into its whole run, then `panel`, `privacy` and `truth` over
  both slices' `rows` stores, on Linux on aarch64: `privacy` re-draws `bko-direct-2`'s fill, whose
  bytes depend on the platform
  ([B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
  Result, Platform).
- [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)'s
  Runs, Result and Read against over the whole runs, with status `complete`, each fit's training
  time from its `fits.jsonl` line.
- The pairing of each whole B5 run with the
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
  run of its frame, recorded in E25's Runs and Result, with a one-line pointer in B5's Result:
  - each `bko-draw` fill's sha256 in the matching `e25` run is compared with the comparator run's own
    `bko-direct-2` `arm` line, and the count that differ is recorded. A tool's contrast with
    `bko-direct-2` stands for its contrast with `bko-draw` only where every fill is equal. None is
    expected to be: E25's fills were drawn on macOS and B5's on Linux, where a coherent arm's
    Diabetes fill has other bytes, and the donor floor changes the fill of a thinned cell;
  - then `paired --against-run` of `bko-draw` and the core arms from the `e25` run, a thinned one
    from its rescored folders (E25, Runs). Holdouts pair only where both runs score `none` alike,
    and `paired` drops one that does not match with a warning alone, so a reading whose log does not
    show `excluded=0` with every shared holdout paired is recorded as failed, with no figure;
  - the core arms are paired with B4's and B6's generator runs too, which E25 pairs with `bko-draw`
    alone;
  - no comparator is fitted again. `bko-draw-base` draws the bytes of those runs' `bko-direct`;
  - a run whose scores are not on the machine that reads them is recorded as not paired for that
    reason.

**Out.**

- Changing a tool's settings, frames or holdouts. A change is a new named run.

## Acceptance

- B5 is `complete`, each contrast over holdouts 0 to 9 on each of its three frames, with its own
  n and interval, but a run recorded did-not-finish (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 7), whose entry says so.
- Each whole B5 run is paired with its frame's E25 run, failed or not paired, with its reason, and so
  is each B4 and B6 generator run with the core arms.
- Every fit has its `fits.jsonl` line, and every slice folder its `rows` store, but a slice
  recorded did-not-finish, which has none.
- `make check` passes.
