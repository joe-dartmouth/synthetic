---
id: diabetes-groups-frame
title: Add diabetes-groups, a development dataset whose broad concepts hold several narrow ones
status: ready
depends_on: --
blocks: draw-arm
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/dataset-variants, research/diabetes-diagnosis-codes, research/ontology-mapping-design
---

# Add diabetes-groups, a development dataset whose broad concepts hold several narrow ones

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[`draw-arm`](draw-arm.md) builds a draw for a broad concept with several narrow ones, and the frame
of [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)'s model-judged
mapping, `diabetes-codes-auto-local`, cannot exercise it: 3 label-1 records there carry a narrow
concept. No other Diabetes 130 or Synthea frame holds such a broad concept at a usable count. The
draw needs a development frame that holds one at a mid-range conditional before any confirmatory run
reads it.

## Scope

**In.**

- A base dataset `diabetes-groups`: every field of the `diabetes` frame, plus three indicator
  columns, each read from `diag_1`, `diag_2` and `diag_3` through its MONDO concept's pinned xref:

  | Column | Concept | Xref |
  |---|---|---|
  | `cardiovascular_disorder` | `MONDO:0004995` | `ICD9:420-429` |
  | `cerebrovascular_disorder` | `MONDO:0011057` | `ICD9:430-438` |
  | `pulmonary_emphysema` | `MONDO:0004849` | `ICD9:492` |

- Its `is_a` pairs, 9 with 8 kept after the transitive reduction:
  - cardiovascular disorder over essential hypertension, acute myocardial infarction, heart failure
    and cerebrovascular disorder;
  - COPD over chronic bronchitis and pulmonary emphysema;
  - cerebrovascular disorder over cerebral artery occlusion;
  - chronic kidney disease over diabetic kidney disease;
  - cerebral artery occlusion under cardiovascular disorder, the one implied pair.
- The mapping rows, in a tuple of their own, `GROUP_MAPPINGS` (`src/bko/ontology/icd9.py`), checked
  against the pinned release and outside `ICD9_MAPPINGS` and the `elk` scope, so no existing frame's
  rows change. They are `Icd9Mapping` rows. Its `__post_init__`
  (`src/bko/ontology/icd9.py:52-64`) is widened to accept an `ICD9:<first>-<last>` xref when `codes`
  is exactly every category of that range, and refuses any other xref as it does for the existing
  rows. The indicator's description names the range.
- `Dataset.DIABETES_GROUPS`, loaded by name through `load_diabetes`.
- A digest layer in a new `tests/test_base_unchanged.py`: one digest per unit that adds `RUNS`
  entries, and one over every arm spec of the base commit. `ADDED` holds the run keys per unit and
  `LATER` their union. The filter of `test_no_existing_run_changed`
  (`tests/test_evaluate_comparator_runs.py`) becomes `key not in COMPARATOR_RUNS.keys() | LATER`,
  and the literal `MAIN_DIGEST` is unchanged.
- A new ADR under `docs/adr/research/`, named `diabetes-groups-frame`, which says the frame is built
  to exercise the draw, and holds what each family tests and does not:
  - the cardiovascular concept's conditional in the label group is 0.552 to 0.586, and the cap of
    `draw-arm` binds for it on 45 of 100 holdouts at 0.985 and on 100 of 100 at 1.0. At 1.0 it alone
    caps: COPD's, the kidney pair's and the cerebrovascular pair's parts cap on no holdout there and
    are drawn uncapped in the same fills;
  - the cerebrovascular pair is a closure, since its codes contain 434, and the frame's one
    reduction;
  - COPD's conditional comes from the pseudo-count alone (3 of 2,536 and 0 of 313 records
    co-occur), and its cap binds on 16 holdouts at 0.985; the kidney pair's on 13.
- The ADR's disclosures:
  - 420-429 is ICD-9's group of other forms of heart disease, narrower than the concept's name: 0.12
    of the hypertension records show it. It is chosen over the concept's other xref, 390-459, from
    record counts, for its mid-range conditional, before any score;
  - the pooled conditional gives a hypertension-only record the same chance as a heart-failure one,
    where the data have 0.12 and 1.00;
  - at 1.0 the shrunk conditional is at least 0.5 for any family, and the cap overwrites the
    cardiovascular concept's, so that concept's data conditional is exercised on the unclamped
    holdouts at 0.985;
  - the cardiovascular concept's capped conditional still overshoots the removed records' own at
    1.0: 0.782 to 0.818 against 0.528 to 0.578;
  - no Diabetes 130 family reaches the cap's other end, a complement of 1, which stays with
    `draw-arm`'s unit test;
  - neither confirmatory shape is mirrored: exclusive narrow concepts on one field, as SUPPORT2's
    `dzgroup`, and narrow concepts that share one diagnosis donor group, as NHAMCS's.
- ADR [`research/ontology-mapping-design`](../docs/adr/research/ontology-mapping-design.md), for the
  range xref; the data section of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#data);
  [RESEARCH section 11, Data](../docs/RESEARCH.md#data); the `datasets` and `ontology` READMEs.

**Out.**

- Any `RUNS` entry on the frame. [`draw-arm`](draw-arm.md) registers the first.
- Any change to an existing dataset's field rows.

**Findings from planning.**

- The counts and conditionals above are read from the 69,283 records and the training splits of E6's
  100 holdouts on 2026-12-27, with no draw. Each range of a conditional is over those 100 holdouts.
  The ADR cites the command that derives each figure it holds.
- Each xref has one holder in `data/mondo/2631e8e165d41def/mondo.obo`, read on 2026-12-27.
- `bko.ontology check` reads an xref and its holders, never a row's code list, so the constructor is
  the one guard of the list.

## Acceptance

- Gate tests cover:
  - a range row accepted with exactly its range's categories, and refused with its first alone or
    with one outside it, and any other xref refused;
  - the existing ICD-9 rows equal to a digest taken before the edit;
  - the frame's field tuple equal to a literal, and its shared columns equal to the `diabetes`
    frame's on the toy archive;
  - an indicator read from each of the three diagnosis fields, category 429 included.
- `--releases` tests are run and pass: `check` returns no problem on the three rows, and the frame's
  pairs equal the literal list above, with four narrow concepts under `MONDO:0004995`, two under the
  COPD concept, `(MONDO:0000944, MONDO:0004995)` the one implied pair and no nested pair.
- The run and arm digests hold, `test_no_existing_run_changed` passes with its new filter and the
  same `MAIN_DIGEST`, and `tests/test_unrun_frames.py` is unchanged.
- `make check` passes.
