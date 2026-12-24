---
id: direct-three-results
title: Run bko-direct-3 on its development frame and name the confirmatory candidate
status: blocked
depends_on: direct-three-arm
blocks: evaluate-confirmatory-registration
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate
---

# Run bko-direct-3 on its development frame and name the confirmatory candidate

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The registration fixes its candidate, and the draw `bko-direct-3` adds is read on no development
frame before this run.

## Scope

**In.**

- The runs [`direct-three-arm`](direct-three-arm.md) registers, with `rows`, `panel`, `privacy` and
  `contradictions --rows`.
- For each broad concept with several narrow ones, its share in the drawn rows against its fused
  share, which reads how far the independence product moves the marginal.
- That unit's `docs/EVIDENCE.md` entry: its Runs, Result and Read against, with the candidate rule of
  its Configuration applied. The candidate ADR and RESEARCH section 11 name the arm the rule picks.

**Out.**

- A change to the arm after its scores are read. A change is a new arm.

## Acceptance

- The entry is `complete`, and the candidate ADR names the confirmatory candidate.
- `make check` passes.
