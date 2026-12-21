---
id: evaluate-widening-split-results
title: Run and record the widening split of E22's contrast
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run and record the widening split of E22's contrast

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The widening split of ADR
[`research/automatic-mapping`](../docs/adr/research/automatic-mapping.md), Decision 10, splits
each `bko-direct` fill at its widened records. This unit runs it over E22's `above` branch, so
[E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)'s Read against can
say how much of that contrast travels through the widened records.

## Scope

**In.**

- The reading over `e22-codes-hand-thin` and `e22-codes-auto-local-thin`, into fresh folder ids
  after the last one E22 records.
- E22's Runs rows for it (each folder's files with sha256) and its Read against restated from it.

**Out.**

- Re-branching E22's verdict.

## Acceptance

- Every stage exits 0 at one clean commit, and E22's rows cite each file by sha256.
- `make check` passes, and the docs match.
