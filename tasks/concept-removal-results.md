---
id: concept-removal-results
title: Run the concept removals and read the hand mapping against the permuted one
status: blocked
depends_on: concept-removal-arm
blocks: concept-confirmatory-registration
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run the concept removals and read the hand mapping against the permuted one

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The registration needs a development reading of the primary contrast, and its interval width.

## Scope

This unit runs only if [`concept-similarity-audit`](concept-similarity-audit.md) passes a frame. If
none passes, it is retired with [`concept-removal-arm`](concept-removal-arm.md).

**In.**

- The runs `concept-removal-arm` registers, on the frames the audit passes, with `rows`, `panel`,
  `privacy`, `truth` and `contradictions --rows`.
- That unit's `docs/EVIDENCE.md` entry: its Runs, Result and Read against, with the primary
  contrast's branch, over the holdouts whose log shows the unseen fill ran.

**Out.**

- A change to the arm or the cell rule after its scores are read. A change is a new arm.

## Acceptance

- The entry is `complete`.
- RESEARCH section 11 records whether a superiority hypothesis goes to registration or the result
  is reported as a second null, after E22's `equivalent` for the same contrast.
- `make check` passes.
