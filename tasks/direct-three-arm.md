---
id: direct-three-arm
title: Build bko-direct-3, the composite arm for frames whose is_a pairs bko-direct-2 refuses
status: ready
depends_on: --
blocks: direct-three-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bkb-direct-generation, research/bko-direct-candidate
---

# Build bko-direct-3, the composite arm for frames whose is_a pairs bko-direct-2 refuses

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bko-direct-2` refuses to draw on every confirmatory frame, so no confirmatory run can start with
it as the candidate. `bko.generate.hierarchy.Hierarchy` raises when no `is_a` pair joins two drawn
concepts, or when a broad concept holds more than one narrow one (ADR
[`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Decision 12).
Building the draw plan alone, with no draw, fit or score, reads:

| Frame | `is_a` pairs | `bko-direct-2` |
|---|---|---|
| `support2` | 2 | refused: `MONDO:0004992` holds two narrow concepts |
| `physionet2012` | 0 | refused: no pair |
| `nhamcs` | 29 | refused: 6 broad concepts hold several narrow ones |
| `acs` | 247 | refused: 39 broad concepts hold several narrow ones |

## Scope

**In.**

- An arm `bko-direct-3`: `bko-direct-2`'s spec, and
  - a pair whose two concepts are values of one single-valued field is dropped, since no record
    holds both. Every `acs` pair is one. The mapping rows and the frame decide this, not the
    records;
  - a frame left with no pair draws its concepts as `bko-direct` does, with `bko-coherent`'s free
    fields;
  - a broad concept with several narrow ones is drawn given whether any of them is present, over
    the transitive reduction of the pairs. Its complement reads the chance that any is present as
    `1 - prod(1 - share)`, which treats the narrow concepts as independent, so the broad concept's
    marginal is approximate where they share a descendant.
- A proof by test that its fills equal `bko-direct-2`'s byte for byte on Diabetes 130 and Synthea,
  so [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals) speaks
  for it there.
- Support in every reader that names the direct arms, `trace`, `rows`, `attribution` and
  `privacy`'s donor reuse among them.
- A registered development run on `diabetes-codes`, with
  [E15](../docs/EVIDENCE.md#e15-ancestor-shrunk-shares-on-the-diabetes-codes-frame)'s frame,
  removals and holdouts and the arms `none`, `real`, `bko-direct` and `bko-direct-3` at the quota
  rule `expected-size`: neither Diabetes 130 nor Synthea holds a broad concept with several narrow
  ones, so neither tests that draw. Before registering, a plan build shows `diabetes-codes` holds
  one.
- The decision rule, fixed before the run: `bko-direct-3` is the confirmatory candidate if its
  removed-cell recall under the regression is non-inferior to `bko-direct`'s, the interval wholly
  above -0.0480, at both removal fractions. Otherwise the user decides.
- Both ADRs revised, and RESEARCH section 11's candidate and composite arm. The candidate ADR
  discloses that the arm was designed after the confirmatory frames' mappings and training counts
  were read, and before any score on them.

**Out.**

- Any score, rehearsal, fit or draw on a confirmatory dataset.
- Any change to `bko-direct-2` or a `bko-hier` arm: their draws and refusals stand.
- Other changes to the draw. Each is a variant with its own development entry, under RESEARCH
  section 11's [variant inclusion rule](../docs/RESEARCH.md#variant-inclusion-rule). The candidates
  on record are the exact chance that any narrow concept is present, in place of the independent
  product, and the ideas of [`docs/IDEAS.md`](../docs/IDEAS.md) on `bko-direct`, its group-weight
  sweep and its external prevalence table.

## Acceptance

- `bko-direct-3` plans on `support2`, `physionet2012`, `nhamcs`, `acs` and `diabetes-codes`.
- A test holds its fills equal to `bko-direct-2`'s on Diabetes 130 and Synthea.
- `bko-direct-2`'s and the `bko-hier` arms' existing tests pass unchanged.
- `make check` passes.
