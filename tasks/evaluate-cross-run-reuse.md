---
id: evaluate-cross-run-reuse
title: Read a fill's panel and privacy rows from an earlier run that holds the same bytes
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/cross-run-reuse
---

# Read a fill's panel and privacy rows from an earlier run that holds the same bytes

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The comparator runs B4, B5 and B6 hold `none`, `real` and `bko-direct` beside one tool, on E12's
and E13's frames, holdouts and seeds, so those three arms' fills equal E12's and E13's byte for
byte. Their `panel` and `privacy` rows are computed again for each comparator run.

**Findings from planning.** Checked on 2026-12-16: the B runs' shared arms take E12's and E13's
settings unchanged (`src/bko/evaluate/runs_comparators.py`, `FRAMES`), so about three quarters of
each B run's readings repeat an earlier run's.

## Scope

**In.**

- A reading that, for an arm whose stored fill's sha256 and reading inputs equal an earlier run's,
  copies that run's rows and names the source run and digest in its log, in place of computing
  them.
- A new ADR under `docs/adr/research/` on when a row may be reused and how a reader traces it.

**Out.**

- Reuse across commits whose reading code differs, which the ADR must refuse.

## Validation before a run

Required. Before a run reads reused rows, recompute one B run's shared-arm rows in full and
compare them with the reused ones byte for byte; the PR states which. The gain shrinks after
[`evaluate-fast-distances`](evaluate-fast-distances.md), so measure what remains before starting.

## Acceptance

- Tests reuse rows only on equal digests and inputs, refuse on any difference, and log the source.
- `make check` passes, and the docs match.
