---
id: generate-direct-pattern-cache
title: Compute each source record's concept pattern once per draw
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Compute each source record's concept pattern once per draw

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bko-direct`'s draw filters source records by whether each shows exactly a group's drawn concepts
(`pattern` and `matching` in `src/bko/generate/patterns.py`), evaluating every mapping row of
every concept for a record each time a group and pattern asks. The same record is tested again
for every group and pattern it meets, in `score`, in `rows` and in `privacy`'s donor re-draw.

**Findings from planning.** Profiled with cProfile on 2026-12-16 at commit `0e3bace`: in an E18
`privacy` holdout's `bko-direct` donor re-draw, this filtering took 23 of the re-draw's 37 s.

## Scope

**In.**

- Each source record's applying concepts computed once per draw, keyed by its row position, and
  the filter read from them, with the records, their order and every draw unchanged.

**Out.**

- Any change to what `bko-direct` draws. The unit's boundary is the guard ADR
  [`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md) names in its
  Enforcement (its Pinned by list): every test there passes unchanged.

## Validation before a run

Required. A run scored after the change draws and re-draws with the same new code, so its own
sha256 checks cannot catch a slip. Before a big run, re-draw at the branch the `bko-direct` fill of
one recorded holdout on each registered frame family (Diabetes 130, Synthea, UCI and the new
datasets' frames that a registered run reads) and compare each sha256 with the recorded `arm`
line; `trace` on a recorded holdout does this. The PR states which.

## Acceptance

- Every test in the ADR's Pinned by list passes unchanged, and a test compares the cached filter
  with `pattern` over fixture records with missing values, multi-row mappings and a record
  matching several concepts, on more than one frame, with no state carried between draws.
- `make check` passes, and the docs match.
