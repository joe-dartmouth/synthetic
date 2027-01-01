---
id: paper-baselines-llm-rest
title: Complete B5, pair its runs with E25 and check four papers' training times
status: ready
depends_on: --
blocks: paper-scarcity-results, draw-tool-privacy-readings
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Complete B5, pair its runs with E25 and check four papers' training times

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
  complete slices, on Linux on aarch64 with an NVIDIA GB10, both slices of a run on one machine
  (ADR
  [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md),
  Decision 6). Each slice holds its run's arms, `bko-direct-2` the candidate and the quota rule
  `expected-size` run-wide (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 6). Each slice is `score` with `--fills` and `--fits`, then `rows`.
- `merge` of each run's two slices into its whole run, then `panel`, `privacy` and `truth` over
  both slices' `rows` stores, on Linux on aarch64, the platform that drew the fills
  ([`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#platforms), Platforms).
- [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)'s
  Runs, Result and Read against over the whole runs, with status `complete`, each fit's training
  time from its `fits.jsonl` line.
- The pairing of each whole B5 run with the
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
  run of its frame, recorded in E25's Runs and Result, with a one-line pointer in B5's Result:
  - each `bko-draw` fill's sha256 in the matching `e25` run is compared with the comparator run's
    own `bko-direct-2` `arm` line, and the count that differ is recorded. A tool's contrast with
    `bko-direct-2` stands for its contrast with `bko-draw` only where every fill is equal. None is
    expected to be: E25's fills were drawn on macOS and B5's on Linux, where a coherent arm's
    Diabetes fill has other bytes, and the donor floor changes the fill of a thinned cell;
  - then `paired --against-run` of `bko-draw` and the core arms from the `e25` run, a thinned one
    from its rescored folders (E25, Runs), leaving out the arms E25's Result, Core-arm pairing,
    leaves out. A holdout pairs only where `none`'s held-out ratio, `dcr-p5` and `dcr-median` and
    the flagged cells' fingerprint are equal in both runs (`bko.evaluate.beside.pairable`, which
    can also drop a holdout for a copied test record). `paired` drops one that does
    not match with a warning alone, so a reading whose log does not show `excluded=0` with
    every shared holdout paired is recorded as failed, with no figure;
  - no comparator is fitted again. `bko-draw-base` draws the bytes of those runs' `bko-direct`;
  - a run whose scores are not on the machine that reads them is recorded as not paired for that
    reason.
- The training time each of four papers reports, read from the paper: CuTS (`vero-2024`) and TabPFN
  (`hollmann-2025`) for
  [B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
  ARF (`watson-2023`) and ForestDiffusion (`jolicoeur-martineau-2023`) for
  [B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals).
  Each goes in its [`docs/literature.md`](../docs/literature.md) entry and its Result's Fit time,
  as the figure with its dataset and hardware, or as none reported.

**Out.**

- Changing a tool's settings, frames or holdouts. A change is a new named run.

## Acceptance

- B5 is `complete`, each contrast over holdouts 0 to 9 on each of its three frames, with its own
  n and interval, but a run recorded did-not-finish (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 7), whose entry says so.
- Each whole B5 run is paired with its frame's E25 run, failed or not paired, with its reason.
- B4's and B6's Fit time says what each of the four papers reports, or that it reports none.
- Every fit has its `fits.jsonl` line, and every slice folder its `rows` store, but a slice
  recorded did-not-finish, which has none.
- `make check` passes.
