---
id: evaluate-composite-dev-results
title: Run bko-direct-2 on the development frames and name the confirmatory candidate
status: ready
depends_on: --
blocks: evaluate-confirmatory-registration, slm-lora-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run bko-direct-2 on the development frames and name the confirmatory candidate

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Variants can interact. `bko-hier-w`'s `is_a` shares draw the mapped fields that
`bko-coherent`'s trees then condition the free fields on, and `bko-coherent` brings E17's
privacy shift against `bko-direct`. The composite's own runs say whether the composition holds.

## Scope

**In.**

- The composite's development runs, registered in
  [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals), with
  every reading the variant entries E14 to E17 and E20 of [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) record.
- The [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry's Result.
- `trace` and `attribution` readings of `bko-hier-w`'s and `bko-coherent`'s fills, which E16 and
  E17 did not run, beside the composite's: ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md), Decision 7,
  reads attribution per arm, with a class for `bko-coherent`'s leaf donors.

**Out.**

- Changing the composition after the run. A composite that fails the non-inferiority margin is
  reported, and unit
  [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) registers
  `bko-direct` as candidate with `bko-direct-2` as an arm.

## Acceptance

- The entry is `complete` and names the confirmatory candidate.
- `make check` passes.
