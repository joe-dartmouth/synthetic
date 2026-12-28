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

If [`concept-similarity-audit`](concept-similarity-audit.md) passes no development frame, this unit
is [retired](concept-similarity-audit.md#retirement).

**In.**

- Every run [`concept-confirmatory-registration`](concept-confirmatory-registration.md) registers,
  at its tag, with `rows`, `panel`, `privacy`, `truth`, `contradictions --rows` and `attribution`.
- Every registered contrast, null or not, and a deviations paragraph.

**Out.**

- Any contrast not registered, except one labelled exploratory.

## Acceptance

- The entry is `complete`, its contrasts are the registered list, and each run's commit is the
  tag's.
- The board's Paper readiness section states the venue the retarget rule gives.
- `make check` passes.
