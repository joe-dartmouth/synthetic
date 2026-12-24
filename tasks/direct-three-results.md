---
id: direct-three-results
title: Run bko-direct-3 on the Diabetes codes frame and name the confirmatory candidate
status: blocked
depends_on: direct-three-arm
blocks: evaluate-confirmatory-registration
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate
---

# Run bko-direct-3 on the Diabetes codes frame and name the confirmatory candidate

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The registration fixes its candidate, and the draw `bko-direct-3` adds is read on no development
frame before this run.

## Scope

**In.**

- The registered `diabetes-codes` runs of [`direct-three-arm`](direct-three-arm.md), with `rows`,
  `panel`, `privacy` and `contradictions --rows`.
- The entry's Runs, Result and Read against, and that unit's decision rule applied: the candidate
  ADR and RESEARCH section 11 name the arm the rule picks.

**Out.**

- A change to the arm after its scores are read. A change is a new arm.

## Acceptance

- The entry is `complete`, and the candidate ADR names the confirmatory candidate.
- `make check` passes.
