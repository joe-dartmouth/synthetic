---
id: evaluate-fit-memo
title: Fit each identical classifier input once per holdout
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Fit each identical classifier input once per holdout

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Within one holdout, two arms can hand a classifier the same ordered training rows and weights:
`none` and an arm whose fill adds no row and leaves the weights alone, for example. Each is
fitted again. `class-weight` adds no row but changes the weights (ADR
[`research/classifier-panel`](../docs/adr/research/classifier-panel.md)), so it is not such a
case.

**Findings from planning.** Estimated on 2026-12-16 from the `score` profiles at commit `0e3bace`:
the repeated fits cost little next to the other runtime units, so this unit comes last.

## Scope

**In.**

- A memo within one holdout and one process, keyed by a `hashlib` digest of the ordered training
  rows and their dtypes, the weights, the test rows, the model and its settings, the seed and the
  thread pin, returning read-only probabilities to every arm with that key, logging each hit,
  and replaying each per-fit warning per arm.

**Out.**

- The bench models (`classifier.BENCH_MODELS`), each of whose fits writes its own provenance line
  per arm, and sharing fits across holdouts, processes or runs.

## Validation before a run

None beyond the gate: tests compare memo-on rows with memo-off rows, and a key that misses a
difference refits rather than sharing.

## Acceptance

- Tests: two arms with equal inputs share one fit and give the memo-off rows; arms that differ in
  row order, weights alone, seed or settings each refit.
- `make check` passes, and the docs match.
