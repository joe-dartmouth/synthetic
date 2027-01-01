---
id: paper-baselines-results
title: Run the registered comparator runs and record B4, B5 and B6
status: ready
depends_on: --
blocks: paper-baselines-llm-rest, paper-scarcity-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run the registered comparator runs and record B4, B5 and B6

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The comparator code units land each tool's arm, its pilot and its registered development runs;
a results unit runs them ([`direct-index.md`](direct-index.md#what-every-unit-relies-on)), since
the full runs take days to weeks of compute per tool.

## Scope

**In.**

- Every registered `b4-*` and `b6-*` run, and slice `a` of `b5-great-empty`,
  `b5-great-synthea`, `b5-realtabformer-empty` and `b5-realtabformer-synthea` (ADR
  [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md),
  Decision 6), at one tag, each whole run on one machine its arm's device names, since `merge`
  refuses slices whose `versions` lines differ: a `cpu` arm on one of this project's Macs or the
  second machine, a `cuda` arm on the second or third machine, each Linux on aarch64 with an
  NVIDIA GB10. Different runs may run on different machines; each family's Configuration in
  `docs/EVIDENCE.md` names its machine. Each run holds the arms `none`, `real`, `bko-direct`,
  `bko-direct-2` and its tool, `bko-direct-2` the candidate and the quota rule `expected-size`
  run-wide (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 6). Each run is `score` with `--fills`, and
  `--fits` when it has a bench arm, then `rows`, `panel`, `privacy` and `truth` over its `rows`
  store; a `b4-tabpfn-*` run's `panel` takes `--fits` and runs on the third machine (ADR
  [`research/modern-comparators`](../docs/adr/research/modern-comparators.md), Decision 5).
- The Runs, Result and Read against fields of B4 and B6, and B5's Runs, in
  [B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
  [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
  and
  [B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals)
  in [`docs/EVIDENCE.md`](../docs/EVIDENCE.md), with each fit's training time from its
  `fits.jsonl` line beside the training-time figure its paper reports. B5 stays `running`, so
  its Result stays empty: each of its four slice-`a` runs takes a Runs row holding the slice's own
  readings, interim and with no verdict.
- A fit past its tool's ceiling, or a draw past its timeout, which ends that tool's work on that
  frame, recorded did-not-finish at the authors' settings with the progress its log shows and
  the pilot's projection (ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md),
  Decision 7, and its siblings).
- The pairing of each B4 and B6 run with the
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
  run of its frame, recorded in E25's Runs and Result, with a one-line pointer in the comparator
  entry's Result:
  - each `bko-draw` fill's sha256 in the matching `e25` run is compared with the comparator run's own
    `bko-direct-2` `arm` line. They are expected equal only on an emptied cell's fill where that
    run's `hier` line reads `clamped=0`, and the count that differ is recorded. A tool's contrast
    with `bko-direct-2` stands for its contrast with `bko-draw` only where every fill is of that
    kind; on a thinned cell the donor floor makes the two arms differ;
  - then `paired --against-run` of `bko-draw` and the core arms from the `e25` run, a thinned one
    from its rescored folders (E25, Runs). Holdouts pair only where both runs score `none` alike,
    and `paired` drops one that does not match with a warning alone, so a reading whose log does not
    show `excluded=0` with every shared holdout paired is recorded as failed, with no figure;
  - no comparator is fitted again. `bko-draw-base` draws the bytes of those runs' `bko-direct`. The
    core arms get no TabPFN score, since `EXTRA` of `bko.evaluate.panel` names no E25 run;
  - a run whose scores are not on the machine that reads them is recorded as not paired for that
    reason.

**Out.**

- Changing a tool's settings, frames or holdouts after a run starts. A change is a new named run.
- B5's `thin` runs and every B5 slice `b`, which
  [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) runs.
- AugMask, Cai and Ye and Hasny et al., which register no run (ADR
  [`research/recent-method-applicability`](../docs/adr/research/recent-method-applicability.md)).

## Acceptance

- B4 and B6 are `complete`, each contrast with its own n and interval, and B5 is `running` with
  a Runs row for each of its four slice-`a` runs.
- Every fit has its `fits.jsonl` line, and every run folder its `rows` store, but a run recorded
  did-not-finish, which has none and whose entry says so.
- Each B4 and B6 run is paired with its frame's E25 run, failed or not paired, with its reason.
- `make check` passes.
