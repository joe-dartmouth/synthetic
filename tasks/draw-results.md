---
id: draw-results
title: Run bko-draw and its core ablations and name the confirmatory candidate
status: blocked
depends_on: draw-arm, draw-ablations
blocks: evaluate-confirmatory-registration
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate
---

# Run bko-draw and its core ablations and name the confirmatory candidate

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The registration fixes its candidate, and the draw `bko-draw` adds is read on no development
frame before this run.

## Scope

**In.**

- The runs [`draw-arm`](draw-arm.md) and [`draw-ablations`](draw-ablations.md) register, with
  `rows`, `panel`, `privacy` and `contradictions --rows`.
- For each broad concept with several narrow ones, its share in the drawn rows against its fused
  share, which reads how far the independence product moves the marginal.
- `paired --against-run` of the new arms with each comparator run recorded by then, on the machine
  that ran it, since holdouts pair only where both runs score `none` alike. First the sha256 of
  each `bko-draw` fill is checked against that run's own `bko-direct-2` `arm` line. `paired` drops a
  holdout that does not match with a warning alone, so a reading whose `excluded` is not 0 is
  recorded as failed. A run recorded later is paired by the unit that cites it.
- Each unit's `docs/EVIDENCE.md` entry: its Runs, Result and Read against, with the candidate rule
  of `draw-arm`'s Configuration applied. The candidate ADR and RESEARCH section 11 name the arm the
  rule picks.

**Out.**

- A change to the arm after its scores are read. A change is a new arm.

## Acceptance

- Each entry is `complete`, and the candidate ADR names the confirmatory candidate.
- The entry holds the drawn against fused shares, and its logs show the several-narrow draw in the
  removed cell; without it the candidate rule says nothing of the added draw.
- `make check` passes.
