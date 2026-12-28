---
id: evaluate-confirmatory-results
title: Run every confirmatory run at the tag and report every registered contrast
status: blocked
depends_on: evaluate-confirmatory-registration
blocks: evaluate-crc-acs-results, paper-scarcity-results
parallel_safe: true
milestone: direct-method-research
paid: true
adrs: research/data-contradiction-handling, research/record-explainability, research/membership-inference-reading
---

# Run every confirmatory run at the tag and report every registered contrast

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The study's claim rests on these runs.

## Scope

**In.**

- Every confirmatory run unit
  [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) registers, at its
  tag.
- The `bko` ablation at both fractions through `launch`, each run under its registered ceiling, with
  the estimate in its Runs row first. These are the only paid calls, and each launch waits for the
  user's word.
- `rows`, `panel`, `privacy` and `contradictions --rows` (ADR
  [`research/data-contradiction-handling`](../docs/adr/research/data-contradiction-handling.md),
  Decision 2), `attribution` (ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md), Decision 7),
  and `privacy`'s match attack and
  donor reuse (ADR [`research/membership-inference-reading`](../docs/adr/research/membership-inference-reading.md)).
- Every registered contrast reported, null or not, with its family's `p_holm` at the registered size
  and its branch by the registered decision table.
- A deviations paragraph.

**Out.**

- Any contrast not registered, except one labelled exploratory.

## Acceptance

- Each [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry is `complete`, with its verdict and its
  runs' sha256s.
- Each entry records the sha of the tag object `registration/confirmatory` and its commit, equal to
  those the registration's pull request comment holds, and the `commit=` of each run's `versions`
  line equals that commit.
- `make check` passes.
