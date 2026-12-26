---
id: concept-removal-arm
title: Remove a concept from training and build the arm that fills it from the ontology
status: blocked
depends_on: draw-arm
blocks: concept-removal-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/ancestor-shrunk-shares, research/matched-knowledge-controls, research/automatic-mapping, research/no-mapping-ablation
---

# Remove a concept from training and build the arm that fills it from the ontology

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Every removed cell of a run is an age band, a sex and a label, and the ontology says nothing about
age or sex. At full removal of such a cell `bko-direct` takes every concept share from the label
group, and on E6's frame it draws `bko-nomap`'s distribution (ADR
[`research/no-mapping-ablation`](../docs/adr/research/no-mapping-ablation.md), Consequences).
Complete absence can favour the ontology only where the absent thing is a concept the ontology
places, so that its `is_a` neighbours say what it looks like.

## Scope

**In.**

- A removal by concept on `diabetes-codes`. At 1.0 every training record, of both labels, whose
  `diag_1` shows the removed leaf leaves each holdout's training split, so the concept is unseen.
  The test split keeps its records.
- The cells, by a rule fixed before any score and read from training counts alone: each mapped leaf
  of `diag_1`'s tree (ADR
  [`research/ancestor-shrunk-shares`](../docs/adr/research/ancestor-shrunk-shares.md), Decision 3)
  with a sibling leaf that holds training records, and with a floor of test label-1 records set from
  E6's interval widths.
- A new arm: `bko-draw`, plus a fill of an unseen concept from the other leaves of its nearest
  ancestor. Those leaves give the donors and the label rate, and the frame's codebook gives a code
  of the concept. On a request with no unseen concept it draws `bko-draw`'s bytes.
- Matched controls on the same holdouts:
  - the arm under the permuted mapping (`bko.ontology.automatic.permuted`), the control for what
    the mapping knows;
  - the arm with donors from the whole training split, which pools with no hierarchy;
  - `none` and `real`.
- The reading, in RESEARCH section 11. The primary contrast is the hand mapping minus the permuted
  mapping on removed-concept recall at 1.0, under both models, branched by the
  [control reading rule](../docs/RESEARCH.md#control-reading-rule). Flagged AUC-PR, flagged Brier
  and `truth`'s fidelity are read beside it.
- One thin fraction beside 1.0, the smallest that leaves the concept 5 to 19 training records. It is
  secondary and descriptive, outside the primary's Holm family.
- Named `RUNS` entries, and a `docs/EVIDENCE.md` entry at `not yet run`.
- A new ADR under `docs/adr/research/` for the removal, the cell rule, the arm and the reading.

**Out.**

- Every confirmatory frame.
- Any change to an existing arm's draw, or to an existing `RUNS` entry.

**Findings from planning.**

- `Removal.cell` is a `Stratum` (`src/bko/evaluate/experiment.py`), so this is a new kind of
  removal. A run whose removal is a `Stratum` keeps its value and its bytes.
- `bko-tree` cannot be the arm: a leaf no training record shows gets share 0 (ADR
  `research/ancestor-shrunk-shares`, Decision 4's group term).
- [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) reads hand minus
  permuted `equivalent` on `bko-hier-w` and `bko-tree`, on a cell of age and sex.
- The tree fields of `diabetes-codes` are `diag_1`, `diag_2` and `diag_3`.

## Acceptance

- A fixture shows the permuted mapping changing the donor pool and the drawn records at a fixed
  seed.
- A test holds the draw with no unseen concept equal to `bko-draw`'s bytes.
- A test constructs each new `NamedRun`, and the existing digest tests pass unchanged.
- `make check` passes.
