---
id: concept-removal-arm
title: Remove a concept from training and build the arm that fills it from the ontology
status: blocked
depends_on: draw-arm, concept-similarity-audit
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

Built only on a frame that [`concept-similarity-audit`](concept-similarity-audit.md)'s rule passes.
The audit gates the frame, not each cell. If no frame passes, this unit is
[retired](concept-similarity-audit.md#retirement).

**In.**

- A removal by concept on each frame the audit passes, taking the field and the leaf, so another
  frame can use it. At 1.0 every training record, of both labels, that shows the leaf's concept in
  any mapped field leaves each holdout's training split, so the concept is unseen. The test split
  keeps its records.
- The cells, by a rule fixed before any score and read from record counts alone: each mapped leaf
  of `diag_1`'s tree (ADR
  [`research/ancestor-shrunk-shares`](../docs/adr/research/ancestor-shrunk-shares.md), Decision 3)
  with a sibling leaf that holds training records, and with a floor of test label-1 records set from
  E6's interval widths.
- A new arm, `bko-draw-concept`: `bko-draw`, plus a fill of an unseen concept from the other leaves
  of its nearest ancestor. Those leaves give the donors and the label rate, and the frame's codebook
  gives a code of the concept. On a request with no unseen concept it draws `bko-draw`'s bytes.
- Matched controls on the same holdouts:
  - the arm under the permuted mapping (`bko.ontology.automatic.permuted`), the control for what
    the mapping knows;
  - the arm with donors from the whole training split, which pools with no hierarchy;
  - `none` and `real`.
- The reading, in RESEARCH section 11. The primary contrast is the hand mapping minus the permuted
  mapping on removed-concept recall at 1.0, under both models: recall over the test label-1 records
  whose `diag_1` shows the removed leaf, a new scope `score` writes. It is branched by the
  [control reading rule](../docs/RESEARCH.md#control-reading-rule). Flagged AUC-PR, flagged Brier
  and `truth`'s fidelity are read beside it.
- One thin fraction beside 1.0, the smallest that leaves the concept 5 to 19 training records. It is
  secondary and descriptive, outside the primary's Holm family.
- One log line per holdout and fill: the records removed, the leaves that gave donors and how many,
  the label rate, the code given and whether the unseen fill ran. A holdout with no donor of a
  label it needs refuses.
- Support for the new removal and the new arm in every reader, `rows`, `panel`, `privacy` with its
  donor reuse, `truth`, `contradictions --rows` and the `experiment` log line among them.
- Named `RUNS` entries on each frame the audit passes, and a `docs/EVIDENCE.md` entry at
  `not yet run`.
- A new ADR under `docs/adr/research/` for the removal, the cell rule, the arm and the reading.

**Out.**

- Every confirmatory frame.
- The comparators. The removal changes the training split, so their fits would be new, and
  [`concept-confirmatory-registration`](concept-confirmatory-registration.md) holds them.
- Any change to an existing arm's draw, or to an existing `RUNS` entry.

**Findings from planning.**

- Two development frames were read from their records during planning. `concept-similarity-audit`
  derives the distance figures again under its registered measure. The figures below were counted in
  memory on 2026-12-26 over E6's 100 splits, with no generation, no classifier and no script kept:
  - on `diabetes-codes`, applying the cell rule to record counts picks pneumonia alone. Counting the
    label-1 records among its donors, the records of its sibling leaves, gives 1 to 3. Comparing
    those donors with the donors under `diabetes-codes-permuted` finds the same records;
  - on `diabetes-codes-auto-local`, counting the test label-1 records whose `diag_1` shows each
    concept leaves heart failure alone above a floor of 52. The count is over `diag_1`: heart
    failure's smallest over seeds 0 to 99 is 70 there and 205 in any diagnosis field, diabetes
    mellitus's 0 and 161, essential hypertension's 1 and 110 (counted again on 2026-12-27). By total
    variation distance, heart failure's siblings lie farther from it than the whole split does, and
    farther than 85% of the 164 usable permutations do.
- `Removal.cell` is a `Stratum` (`src/bko/evaluate/experiment.py`), so this is a new kind of
  removal. A run whose removal is a `Stratum` keeps its value and its bytes. `truth`, `reference`,
  `provenance` and `prepare` in `bko.evaluate` read `removal.cell` as a `Stratum`.
- Removing by `diag_1` alone would leave the concept seen: `diabetes-codes` maps each code on
  `diag_1`, `diag_2` and `diag_3` (`src/bko/ontology/code_frames.py`), so other records show it.
- `bko-tree` cannot be the arm: a leaf no training record shows gets share 0 (ADR
  `research/ancestor-shrunk-shares`, Decision 4's group term).
- [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) reads hand minus
  permuted `equivalent` on `bko-hier-w` and `bko-tree`, on a cell of age and sex.
- The tree fields of `diabetes-codes` are `diag_1`, `diag_2` and `diag_3`.

## Acceptance

- On a planted split with the leaf's code in `diag_1` of some records and `diag_2` of others, no
  training record shows the concept at 1.0, both labels leave, and the test split is unchanged.
- Tests hold to literals the cells the rule picks, the donors, label rate and code of an unseen
  fill, the records the thin fraction leaves, and removed-concept recall.
- The arm and its whole-split control draw different records on a planted split.
- A fixture shows the permuted mapping changing the donor pool and the drawn records at a fixed
  seed.
- A test holds the draw with no unseen concept equal to `bko-draw`'s bytes.
- A holdout with no donor of a label it needs refuses with a message naming the holdout and the
  label, and a test holds the per-holdout log line to a literal.
- A test holds each new `NamedRun` to literals, and each reader's test covers the new removal.
- The rules of [What every unit relies on](direct-index.md#what-every-unit-relies-on) for recorded
  runs and for a new run family hold, and the existing digests hold. `tests/_named_run_keys.py`,
  which lists every run name, gains the new ones, and `ADDED` in `tests/test_base_unchanged.py`
  gains this unit's keys and its layer's digest. The new runs are spliced before
  `**COMPARATOR_RUNS`, so `test_run_names_precede_p1_id` holds.
- `make check` passes.
