---
status: accepted
topic: research
created: 2026-12-27
updated: 2026-12-27
---
# The diabetes-groups frame adds three ICD-9 group indicators to exercise the hierarchy draw

## Context

[`tasks/draw-arm.md`](../../../tasks/draw-arm.md) specifies `bko-draw`, which draws a broad concept
given whether any of its narrow concepts is present, and caps the conditional where the complement
would clamp. Below, `s_B` is the broad concept's fused share, and a broad concept's conditional is
the share of the records showing any of its narrow concepts that show it too.

The development frames cannot exercise that draw. In the `diabetes` frame and Synthea's no broad
concept holds several narrow ones, and in the model-judged frame `diabetes-codes-auto-local`, whose
one such concept is `MONDO:0005249`, 3 label-1 records carry a narrow one. The draw needs a
development frame that holds one at a mid-range conditional before any confirmatory run reads it.

MONDO puts ICD-9 ranges on some group concepts as xrefs. `MONDO:0004995` (cardiovascular disorder)
carries `ICD9:420-429` and `ICD9:390-459`, `MONDO:0011057` (cerebrovascular disorder)
`ICD9:430-438`, and `MONDO:0004849` (pulmonary emphysema) `ICD9:492`. Each of these xrefs has one
holder (`grep -nE '^xref: ICD9:(390-459|420-429|430-438|492) '` over the pinned `mondo.obo`,
snapshot `2631e8e165d41def`, MONDO `releases/2026-10-06`, 2026-12-27).

## Decision Drivers

* **Must hold a broad concept over several narrow ones at a mid-range conditional**, in records
  that show the narrow ones often.
* **Must leave every existing dataset's records, frame and rows byte for byte**, since their run
  folders are re-read under identity checks.
* **Must map each concept by an xref the pinned release states.**
* **Must be chosen before any draw or score on it**, and say from what it was chosen.

## Decision

1. **The purpose.** `diabetes-groups` is a development dataset built to exercise the hierarchy draw.
   It is not a frame an analyst would choose for the cohort, and it is not confirmatory data.
2. **The dataset.** `Dataset.DIABETES_GROUPS` is a base dataset, not a variant, since it adds
   columns its base lacks (ADR [`research/dataset-variants`](dataset-variants.md)). It reads the
   pinned archive, cohort, label and age edges of `diabetes`, holds every column of that frame, and
   adds three indicators before the label, each 1 where any of `diag_1`, `diag_2` and `diag_3` falls
   in its categories:

   | Column | Concept | Xref |
   |---|---|---|
   | `cardiovascular_disorder` | `MONDO:0004995` | `ICD9:420-429` |
   | `cerebrovascular_disorder` | `MONDO:0011057` | `ICD9:430-438` |
   | `pulmonary_emphysema` | `MONDO:0004849` | `ICD9:492` |

3. **The rows.** `GROUP_MAPPINGS` holds the three as `Icd9Mapping` rows, under the range rule of ADR
   [`research/ontology-mapping-design`](ontology-mapping-design.md). The frame's field rows are
   `diabetes`' with these three before the lab rows.
4. **The `is_a` pairs.** The pinned release joins 9 pairs of the frame's concepts. The transitive
   reduction keeps 8:
   - cardiovascular disorder over essential hypertension, acute myocardial infarction, heart failure
     and cerebrovascular disorder;
   - chronic obstructive pulmonary disease (COPD) over chronic bronchitis and pulmonary emphysema;
   - cerebrovascular disorder over cerebral artery occlusion;
   - chronic kidney disease over diabetic kidney disease.

   Cerebral artery occlusion under cardiovascular disorder is the one implied pair.

## Rationale

The cardiovascular concept is the family the frame exists for. Its four narrow concepts are common,
and its conditional in the label group is mid-range, so a draw that forces the broad concept and one
that ignores the narrow ones both miss it.

The counts below read the cohort's 69,283 records and the training splits of E6's 100 holdouts, with
E6's cell `(6-7, male, 1)` thinned at 0.985 or removed at 1.0. They involve no draw, no fit and no
score. Each range is the least and greatest value over the 100 holdouts. The part is computed as
[`tasks/draw-arm.md`](../../../tasks/draw-arm.md) states it, at pseudo-count 20. One command derives
every figure of this section and the next:

    uv run --no-sync python scratchpad/diabetes-groups-counts/counts.py

It writes `summary.txt` and `parts.csv` beside itself, all three gitignored: `counts.py` sha256
`933804a07245b02821da93a46553cb238d2b54b912089a54cb6c29eb9a5be0cb`, `summary.txt`
`a472417c4f89200c8606379aebe9c7ca44821c175f1fb3dccd145bedaee504d5`, `parts.csv`
`f21c038513a19b9e532bc28bd78bb1a4cfd9a86170d03dd47c603b8b89edac78` (2026-12-27).

Holdouts, of 100, on which a broad concept's cap binds in the filled cell:

| Broad concept | At 0.985 | At 1.0 |
|---|---|---|
| Cardiovascular disorder | 45 | 100 |
| COPD | 16 | 0 |
| Chronic kidney disease | 13 | 0 |
| Cerebrovascular disorder | 0 | 0 |

What each family tests:

- **Cardiovascular disorder**: a conditional over several narrow concepts. In the label group's
  training records it is 0.552 to 0.585 at 0.985 and 0.554 to 0.586 at 1.0. At 1.0 this concept alone
  caps. The other three parts are drawn uncapped in the same fills.
- **Cerebrovascular disorder**: a closure, since its categories contain 434, so its conditional is
  1. Its narrow concept is also the frame's one reduction, the implied pair above.
- **COPD**: two narrow concepts whose conditional comes from the pseudo-count alone. Of the records
  showing chronic bronchitis, 3 of 2,536 show COPD, and of those showing emphysema 0 of 313; none of
  the 3 is in the label group.
- **Chronic kidney disease**: one narrow concept, the part `bko-direct-2` draws, with a cap that
  binds on some thinned holdouts.

## Consequences

**Gained**: a development frame where the union draw, its cap, a reduced pair and a one-narrow part
all occur in one fill, on real records.

**Accepted**, and to be disclosed beside any reading on the frame:

- **The coding is narrower than the concept's name.** ICD-9 420-429 is the group of other forms of
  heart disease. 0.12 of the records showing hypertension show it (1,208 of 9,866).
- **The coding was chosen from record counts**, for its mid-range conditional and over the concept's
  other xref, `ICD9:390-459`, before any draw or score.
- **The pooled conditional is one chance for unlike records.** The draw gives a record showing
  hypertension the chance it gives one showing heart failure. In the data the two are 0.12 and 1.00,
  since the range contains 428.
- **At 1.0 the cardiovascular concept's data conditional is not exercised.** With no cell record the
  weighted narrow count is at most 20, so the shrunk conditional is at least 0.5 for any family, and
  here the cap overwrites it on every holdout. The data conditional is exercised on the 55 thinned
  holdouts where the cap does not bind.
- **The capped conditional still overshoots.** At 1.0 it is 0.782 to 0.818, where the removed
  records' own is 0.528 to 0.578.
- **One end of the cap is not reached.** Every cap above binds at complement 0. No family of the
  frame reaches complement 1, which only a planted test can cover.
- **Neither confirmatory shape is mirrored**: exclusive narrow concepts on one field, as SUPPORT2's
  `dzgroup` (ADR [`research/support2-frame`](support2-frame.md)), and narrow concepts that share one
  diagnosis donor group, as NHAMCS's (ADR [`research/nhamcs-frame`](nhamcs-frame.md)). Here each
  concept has an indicator of its own.
- **The coherence share is not logged for it.** `bko.evaluate.perturb.read_distribution` reads the
  Diabetes coherence rules on the frame named `diabetes` alone, so a perturbing arm's line on this
  frame reads `incoherent=none`; `contradictions --rows` counts the rules by column and covers it.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| `ICD9:390-459` for cardiovascular disorder | The chapter contains 401, 410, 428 and 430 to 438, every narrow concept's categories, so the pair is a closure and its conditional 1 | 2026-12-27 |
| Adding the columns to `diabetes` | Moves the records and rows every run of record on it reads | 2026-12-27 |
| The rows in `ICD9_MAPPINGS` | `diabetes` reads that tuple, and the ELK comparison's scope is built from it | 2026-12-27 |
| Developing the draw on `diabetes-codes-auto-local` alone | 3 label-1 records carry a narrow concept of its one broad concept over several, too few to read a conditional from | 2026-12-27 |
| A planted synthetic population | Its conditionals would be the team's choice, and the draw's unit tests already plant such cases | 2026-12-27 |

## Enforcement

- Owner: `src/bko/ontology/icd9.py`, `src/bko/ontology/frames.py`, `src/bko/evaluate/dataset.py`,
  `src/bko/evaluate/data_reach.py`, `src/bko/evaluate/data.py`
- Pinned by: `tests/test_ontology_icd9.py` (the three rows, the range rule, the existing rows'
  digest), `tests/test_evaluate_diabetes_groups.py` (the frame's columns, its shared columns equal to
  `diabetes`' on a toy archive, each indicator read from each diagnosis field),
  `tests/test_base_unchanged.py` (every earlier run and arm spec), and
  `tests/test_ontology_groups_pinned.py` with `--releases` (the rows against the pinned release, the
  9 pairs, the implied pair, no nested pair)
- The counts of Rationale: nothing -- convention only

## Reversal Conditions

**A re-pinned MONDO moves an xref or a pair**: `tests/test_ontology_groups_pinned.py` with
`--releases` fails. **Another development frame holds a broad concept over several narrow ones whose
cap stays unbound on some thin holdouts**, as the cardiovascular concept's does here: the same count
over that frame's field rows reads it, and this frame then has no use of its own.

## Related

- [Direct generation draws each mapped concept at its fused share and reads fields from matching records](bkb-direct-generation.md)
- [The ontology mapping: pinned OBO releases read by pronto, and a typed table of sourced rows](ontology-mapping-design.md)
- [A mapping change or a field projection is a new dataset name over its base](dataset-variants.md)
- [The diabetes-codes dataset keeps each ICD-9 diagnosis code and maps it through MONDO's equivalentTo xrefs](diabetes-diagnosis-codes.md)
- [The Diabetes 130 subgroup-removal design: the full adult frame, one thinned cell at the prevalence cutoff, every arm](diabetes-subgroup-removal-design.md)
