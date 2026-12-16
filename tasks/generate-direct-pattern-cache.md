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

- Each source record's applying concepts computed once per draw and the filter read from them,
  with the records, their order and every draw unchanged.

**Out.**

- Any change to what `bko-direct` draws. ADR
  [`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md) and the
  pinned digests fix it, and `direct-index.md` forbids editing the draw; this unit changes how the
  same draw is computed.

## Validation before a run

None beyond the gate: the draw's digests are pinned by tests, and every re-draw in `rows`,
`privacy` and `trace` checks its sha256 against the stored fill, so a slip refuses the run rather
than changing a result. A first run after it lands is its own check.

## Acceptance

- The tests pinning `bko-direct`'s fill digests pass unchanged, and a test compares the cached
  filter with `pattern` over fixture records.
- `make check` passes.
