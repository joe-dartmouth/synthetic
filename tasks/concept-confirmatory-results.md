---
id: concept-confirmatory-results
title: Run the registered concept removals and report every contrast
status: blocked
depends_on: concept-confirmatory-registration
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run the registered concept removals and report every contrast

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

A claim that the ontology helps rests on these runs, and the board's retarget rule
([Paper readiness](direct-index.md#paper-readiness)) reads them.

## Scope

**In.**

- Every run [`concept-confirmatory-registration`](concept-confirmatory-registration.md) registers,
  at its tag.
- Every registered contrast, null or not, and a deviations paragraph.

**Out.**

- Any contrast not registered, except one labelled exploratory.

## Acceptance

- The entry is `complete`.
- The board's Paper readiness section states the venue the retarget rule gives.
- `make check` passes.
