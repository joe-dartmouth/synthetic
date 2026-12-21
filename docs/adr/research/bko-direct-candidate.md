---
status: accepted
topic: research
created: 2026-11-22
updated: 2026-12-21
---
# `bko-direct-2` is the candidate of the direct-method study, and E1's candidate stays `bko`

## Context

E1 registered `bko`, the Messages arm guided by the BKO's gaps, as its candidate, and section 4 of
the plan judges it. The direct arm `bko-direct` draws records from the fused BKB with no API call
(ADR [`research/bkb-direct-generation`](bkb-direct-generation.md)), and no section 4 criterion reads
it. Among the arms whose removed-cell recall E6 could read, `bko-direct` had the highest at full
removal other than `real` ([E6](../../EVIDENCE.md#e6-diabetes-130-subgroup-removal)). The team's
direct-method milestone asks how far that arm goes as a method in its own right, which needs a named
candidate, readings fixed before its controls run, and a statement of which earlier results the
study may lean on.

## Decision Drivers

* **Must keep E1's and E6's registrations intact**, so their verdicts stand as recorded.
* **Must fix how the controls are read before any control runs**, so no reading is chosen after
  its result is seen.
* **Must disclose that the candidate was chosen after E6 was read.**

## Decision

We will make **`bko-direct-2` the candidate of the direct-method study only**, as
[`docs/RESEARCH.md` section 11](../../RESEARCH.md#11-direct-method-study) states it, with
`bko-direct` an ablation arm beside it. E1's and E6's
registered candidate stays `bko`, and their verdicts stand. The study's question, data, ablations,
comparators, published comparisons, synthetic-share ablation, control reading rule, variant
inclusion rule and composite arm's reading live in section 11 and are not copied here.

The study's composite arm, `bko-direct-2`, draws at `bko-hier-w`'s spec (`hierarchy=20.0`) under
`bko-coherent`'s change to the free fields, and its development runs set the quota rule
`expected-size` run-wide, so `bko-direct` is drawn at the same rule in each run. Both parts and
the rule passed their own entries ([E16](../../EVIDENCE.md#e16-conditional-is_a-draws-on-the-diabetes-130-removal),
[E17](../../EVIDENCE.md#e17-coherent-free-fields-on-the-diabetes-130-removal),
[E21](../../EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal)); the composite's
own runs, [E23](../../EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals), read
whether the composition holds. In those runs `bko-direct-2` is the `Experiment.candidate`, so
`compare` reads it against `bko-direct` and `none`. E23's Result reads the composite's
removed-cell recall under the regression non-inferior to `bko-direct`'s on all three runs, so the
variant inclusion rule names it the study's candidate, the arm section 11's readings and the
confirmatory registration judge.

## Rationale

The candidate was chosen after E6's results were read, so E6 cannot test it: section 11 names E6
development data for this study and classifies every register entry as a development result, an
ablation, or not read. Keeping E1's `candidate` unchanged leaves its registered criteria and
verdicts as they were judged. The quota rule is a run's, not an arm's: the composite's runs set
`expected-size`, the rule E21 supported, so `bko-direct` and `bko-direct-2` are asked the same
count per flagged cell and a contrast between them reads the composition, not a quota difference.
Writing the study as its own section, with readings rather than criteria, keeps section 4 the only home of a criterion. Fixing the two rules in the plan before any
control unit lands means a control's result cannot shape how it is read.

## Consequences

**Gained**: a named candidate, fixed readings and a disclosed development set before the controls
run; E1's and E6's records untouched.
**Accepted**: E6, the result that suggested the candidate, counts only as development evidence, so
the study's claims rest on runs not yet made.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Switching E1's `candidate` to `bko-direct` | Rewrites a registered experiment after its results were read; E1's verdicts would no longer be the ones judged | 2026-11-22 |
| Rewriting section 4's criteria around `bko-direct` | Section 4 judges E1; a study chosen after E6 adds readings, not criteria | 2026-11-22 |
| Keeping `bko` as the study's candidate | The study asks about the direct method; `bko` is one of its ablations | 2026-11-22 |
| A companion page for the task set under `docs/` | A set has no companion page; the plan holds the study and the board holds its units | 2026-11-22 |
| `bko-direct` as the study's candidate | E23 read the composite non-inferior to it on removed-cell recall under the regression on all three development runs, so the variant inclusion rule names the composite | 2026-12-21 |
| Making `bko-direct-2` the study's candidate on the strength of its parts' entries | Each part passed alone; whether they hold together is what E23 reads, and a composite becomes the study's candidate only through the variant inclusion rule | 2026-12-14 |
| Reading the composite at `expected-size` against E12's recorded `bko-direct` at `fill-to` | The contrast would mix the composition with the quota rule | 2026-12-14 |

## Enforcement

- Owner: `docs/RESEARCH.md`, with the composite's spec in `src/bko/evaluate/direct_arms.py`, its
  wrapper in `src/bko/evaluate/direct.py` and its runs in `src/bko/evaluate/runs_direct.py`
- Pinned by: `tests/test_evaluate_experiment.py` (E1's and E6's registered `candidate` stays
  `bko`)
- Also pinned by: `tests/test_evaluate_composite.py` (`bko-direct-2`'s spec is `bko-hier-w`'s, its
  wrapper is `bko-coherent`'s, and the E23 runs set `expected-size` run-wide beside `bko-direct`)

## Reversal Conditions

A named comparator reads `below` on the confirmatory primary measure under section 11's control
reading rule; or E1's registered `candidate` changes. For the composition: E23 reads
`bko-direct-2`'s removed-cell recall as not non-inferior to `bko-direct`'s, or a part's target
as lost, on a frame it runs on; or either part's own entry is withdrawn.

## Related

- [E1 evaluation protocol](e1-evaluation-protocol.md)
- [Diabetes 130 subgroup removal design](diabetes-subgroup-removal-design.md)
- [BKB direct generation](bkb-direct-generation.md)
- [Synthea downstream design](synthea-downstream-design.md)
- [Free-field synthesis](free-field-synthesis.md)
- [Share-based quota](share-based-quota.md)
