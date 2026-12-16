---
id: evaluate-fit-memo
title: Fit each identical classifier training set once per holdout
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Fit each identical classifier training set once per holdout

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Within one holdout, several arms can hand a classifier the same training set: `none` and the
arms whose fill adds no row, for example. Each is fitted again.

**Findings from planning.** Estimated on 2026-12-16 from the `score` profiles: under one CPU-hour
across the upcoming runs, so this unit is last in the runtime order.

## Scope

**In.**

- A per-holdout memo keyed by the training set's content digest and the model's settings,
  returning the first fit's probabilities to every arm with that key.

**Out.**

- Sharing fits across holdouts or runs.

## Validation before a run

None beyond the gate: the memo returns the probabilities the fit gives, and a test compares them.

## Acceptance

- A test scores two arms with equal training sets and finds one fit and equal rows.
- `make check` passes.
