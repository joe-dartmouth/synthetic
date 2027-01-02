---
status: accepted
topic: research
created: 2026-11-22
updated: 2027-01-02
---
# `bko-draw` is the confirmatory candidate of the direct-method study, and E1's candidate stays `bko`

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

We will make **`bko-draw` the confirmatory candidate**, the arm the confirmatory registration
judges, on the rule that
[E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s
Configuration fixes before its first run. E24's Result holds the rule's readings and its outcome.
`bko-draw` is `bko-direct-2` with the hierarchy draw of ADR
[`research/bkb-direct-generation`](bkb-direct-generation.md), Decision 13, the donor floor of its
Decision 14 and the exclusive draw of its Decision 15, which draws a field whose concepts exclude
each other as one category. `bko-direct-2` refuses to draw every confirmatory frame, so no
confirmatory run can start with it. The rule stands on E24's recorded fills, which were drawn before
the exclusive draw joined the arm: no frame E24 runs on holds a field it changes, so `bko-draw`
draws those fills' bytes with it or without it. The redraw `e24-123` of E24's Runs found every
`bko-draw` fill equal to its recorded sha256.

**`bko-direct-2` is the development candidate of the direct-method study only**, as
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
`compare` reads it against `bko-direct` and `none`. E23's Result reads the composite's removed-cell
recall under the regression non-inferior to `bko-direct`'s on all three runs, so the variant
inclusion rule names it the development candidate, the arm section 11's development readings judge.

### Core ablations

Each part of `bko-draw` gets an arm that draws as `bko-draw` does with that part off, under a name
that says what is off. ADR [`research/bkb-direct-generation`](bkb-direct-generation.md), Decision
11, holds each one's draw spec, and
[RESEARCH section 11](../../RESEARCH.md#ablations-and-comparators) lists them beside the development
names. The hierarchy draw and the coherent free fields can each be switched off alone, as
`bko-draw-nohier` and `bko-draw-nocoherent` do, and so can the donor floor, as `bko-draw-nofloor`
does, and the exclusive draw, as `bko-draw-noexclusive` does. `bko-draw-base` switches off all four.
The other parts cannot:

| Arm | Part | Why it does not go alone | What the arm does |
|---|---|---|---|
| `bko-draw-nomap` | the mapping table | With no table there is no concept, so no `is_a` pair to draw; `DrawSpec` refuses `hierarchy` without the table | Draws every field but the cell's as a free field, then redraws the fields `bko-draw` redraws, no others |
| `bko-draw-logic` | the data prior on presence | The conditional of an `is_a` pair is read from the shares; `DrawSpec` refuses `hierarchy` at any presence but shares | Draws presence as `bko-logic` does, closure read into fields, then redraws the free fields |
| `bko-draw-kb` | the donor records | A draw with no donor needs presence from logic, and the coherent free fields are copied from training records (ADR [`research/free-field-synthesis`](free-field-synthesis.md)) | Draws at `bko-kb`'s spec, which refuses a frame with a free field |

So a contrast of `bko-draw` with one of these three reads the named part and the `is_a` draw
together, and with `bko-draw-kb` the data prior and the donor floor too, which needs a donor. On a
frame with an exclusive field each reads the exclusive draw with them, since it places a category at
the concepts' shares and none of the three reads a share.

`bko-draw-nohier`, `bko-draw-nocoherent`, `bko-draw-noexclusive`, `bko-draw-nomap` and
`bko-draw-logic` carry the floor, so a contrast with one of them holds it fixed. `bko-draw-base` and
`bko-draw-kb` do not. `bko-draw-nohier`, `bko-draw-nocoherent` and `bko-draw-nofloor` carry the
exclusive draw, so a contrast with one of them holds that fixed too. These are the arms' byte
equalities, one seed against another at equal requests. An exclusive field is one `bko-draw` draws
as one category:

| Arm | Equals | Where |
|---|---|---|
| `bko-draw-base` | `bko-direct` | everywhere |
| `bko-draw-kb` | `bko-kb` | everywhere |
| `bko-draw` | `bko-draw-nofloor` | the floor changes no pick and no cell is redrawn apart |
| `bko-draw` | `bko-draw-noexclusive` | frames with no exclusive field |
| `bko-draw-nohier` | `bko-coherent` | the floor changes no pick, no cell is redrawn apart and the frame has no exclusive field |
| `bko-draw-nocoherent` | `bko-hier-w` | unclamped fills where the reduced selection keeps every pair, the floor changes no pick and the frame has no exclusive field |
| `bko-draw` | `bko-direct-2` | unclamped fills where the reduced selection keeps every pair, the floor changes no pick, no cell is redrawn apart and the frame has no exclusive field |
| `bko-draw-nofloor` | `bko-direct-2` | unclamped fills where the reduced selection keeps every pair and the frame has no exclusive field |

The floor changes a pick only where 1 to 19 of the cell's records show the drawn pattern. In an arm
that redraws the free fields, it also redraws apart a cell of 1 to 19 training records (ADR
[`research/free-field-synthesis`](free-field-synthesis.md), Decision 7, which names the one
exception). It does neither in an emptied cell. `bko-draw`'s drawn concepts equal
`bko-draw-nofloor`'s where the floor redirects no pick, and can leave them once it redirects one,
since concept draws and picks read one random stream. `bko-draw-logic` shares `bko-logic`'s concept
distribution. Its drawn concepts equal `bko-logic`'s where the floor changes no pick, and can leave
them once it changes one, since concept draws and picks read one random stream; its fill also
differs where a free field is redrawn.

- `bko-direct-2` gets no core ablation of its own.
- An arm at a development arm's spec and change draws its bytes, since a fill is seeded by its
  request's seed and not by its arm's name. A core ablation is scored inside its own run even where
  a recorded run holds those bytes, so each contrast is read within one run.
- `bko-draw-kb` runs on `diabetes-supported` alone, the one frame `bko-kb` has a reading on. Synthea
  has no free field either, so the arm would draw there.
- `bko-draw-logic` runs on Synthea as on the `diabetes-groups` and `diabetes` frames. A pattern its
  closure forces and no training record matches widens the group pick (ADR
  [`research/bkb-direct-generation`](bkb-direct-generation.md), Decision 5), so it does not stop the
  run. [E13](../../EVIDENCE.md#e13-control-arms-on-the-synthea-removal)'s `bko-logic` refused
  holdout 8 of the same removal at a commit whose group pick did not widen; E25's Runs record a
  draw-only check in which every `bko-draw-logic` fill of that run drew at its spec without the
  floor, four of them by widening.
- The ablations do not run on `diabetes-codes-auto-local`, whose role is the cap's reading in E24.
- `bko-draw-noexclusive` is in no run of E24 or E25. Their frames hold no exclusive field, so its
  contrast there is 0 by construction. ADR
  [`research/bkb-direct-generation`](bkb-direct-generation.md), Decision 15, names the frames on
  which it differs.

[E25](../../EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)'s
Configuration holds the runs and the readings. It does not enter the candidate rule.

## Rationale

The development candidate was chosen after E6's results were read, so E6 cannot test it: section 11
names E6 development data for this study and classifies every register entry as a development
result, an ablation, or not read. Keeping E1's `candidate` unchanged leaves its registered criteria
and verdicts as they were judged. The quota rule is a run's, not an arm's: the composite's runs set
`expected-size`, the rule E21 supported, so `bko-direct` and `bko-direct-2` are asked the same count
per flagged cell and a contrast between them reads the composition, not a quota difference. Writing
the study as its own section, with readings rather than criteria, keeps section 4 the only home of a
criterion. Fixing the two rules in the plan before any control unit lands means a control's result
cannot shape how it is read.

E24's rule stands beside the
[variant inclusion rule](../../RESEARCH.md#variant-inclusion-rule), which is otherwise the one way a
composite becomes the candidate, because that rule cannot read `bko-draw`:

- It asks a variant to improve a target measure. What `bko-draw` adds to `bko-direct-2` is a draw on
  mappings that arm refuses. It has no target to improve, only recall to keep.
- E23's reading is not `bko-draw`'s. The two arms draw equal bytes only on unclamped fills where
  the floor changes no pick. E23's thinned fills are under the floor, and some of them clamp
  ([E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals), Check
  against E23, holds the counts and the comparison). So the rule reads E24's own runs, on frames
  that hold the added draw.
- A contrast with `bko-direct` alone could pass on the coherent free fields' gain, which
  [E17](../../EVIDENCE.md#e17-coherent-free-fields-on-the-diabetes-130-removal) already reads. So
  E24's rule also reads `bko-draw` against `bko-coherent`, which has no hierarchy draw. At full
  removal that contrast reads the hierarchy draw alone; on a thinned cell `bko-coherent` also lacks
  the donor floor, so it reads the two together.

## Consequences

**Gained**: a named candidate, fixed readings and a disclosed development set before the controls
run; E1's and E6's records untouched.
**Accepted**: E6, the result that suggested the candidate, counts only as development evidence, so
the study's claims rest on runs not yet made.
**Accepted**: two readings count against the part that defines `bko-draw`.
[E25](../../EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
reads `bko-draw` minus `bko-draw-nohier` under boosting on `e25-empty` wholly below 0, with the
regression interval including 0 on all five runs, and
[E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s share
reading has the draw short of its targets on `diabetes-codes-auto-local`.
**To be disclosed**: `bko-draw` was designed after the confirmatory frames' mappings and training
counts were read, and before any score on them; its cap was added after
`diabetes-codes-auto-local`'s counts were read. What had been read of the E24 rule's frames before
the rule was fixed, scores included, is disclosed in [RESEARCH](../../RESEARCH.md#disclosure), and
so is what had been read before the donor floor and the exclusive draw joined the arm.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Switching E1's `candidate` to `bko-direct` | Rewrites a registered experiment after its results were read; E1's verdicts would no longer be the ones judged | 2026-11-22 |
| Rewriting section 4's criteria around `bko-direct` | Section 4 judges E1; a study chosen after E6 adds readings, not criteria | 2026-11-22 |
| Keeping `bko` as the study's candidate | The study asks about the direct method; `bko` is one of its ablations | 2026-11-22 |
| A companion page for the task set under `docs/` | A set has no companion page; the plan holds the study and the board holds its units | 2026-11-22 |
| `bko-direct` as the study's candidate | E23 read the composite non-inferior to it on removed-cell recall under the regression on all three development runs, so the variant inclusion rule names the composite | 2026-12-21 |
| Making `bko-direct-2` the study's candidate on the strength of its parts' entries | Each part passed alone; whether they hold together is what E23 reads, so `bko-direct-2` becomes the study's candidate through the variant inclusion rule, which reads E23, and not through its parts | 2026-12-14 |
| Naming the confirmatory candidate by the variant inclusion rule alone | It names `bko-direct-2`, which refuses every confirmatory frame, and it cannot read `bko-draw`, which adds no target measure; E24's rule reads that arm beside it (Rationale) | 2026-12-28 |
| `bko-direct-2` as the confirmatory candidate | It refuses every confirmatory frame, so no confirmatory run can start with it; E24's rule names `bko-draw` | 2027-01-01 |
| E23's reading as `bko-draw`'s | The two arms' fills differ where a complement clamps ([E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals), Runs) | 2026-12-27 |
| Renaming the development arms to the core ablations' names | Stored scores and fills carry the arm names under identity checks, and a queue tag, a merge or a reading looks a run in flight up by name | 2026-12-28 |
| Reading a core ablation from the recorded run that holds its bytes | The contrast would then join two runs, and the reading asks for one | 2026-12-28 |
| Reading the composite at `expected-size` against E12's recorded `bko-direct` at `fill-to` | The contrast would mix the composition with the quota rule | 2026-12-14 |

## Enforcement

- Owner: `docs/RESEARCH.md`, with the composite's spec in `src/bko/evaluate/direct_arms.py`, its
  wrapper in `src/bko/evaluate/direct.py` and its runs in `src/bko/evaluate/runs_direct.py`, and
  E24's and E25's runs in `src/bko/evaluate/runs_draw.py`
- Pinned by: `tests/test_evaluate_experiment.py` (E1's and E6's registered `candidate` stays
  `bko`)
- Also pinned by: `tests/test_evaluate_composite.py` (`bko-direct-2`'s spec is `bko-hier-w`'s, its
  wrapper is `bko-coherent`'s, and the E23 runs set `expected-size` run-wide beside `bko-direct`)
- Also pinned by: `tests/test_evaluate_draw_arm.py` (`bko-draw`'s spec and wrapper, its bytes equal
  to `bko-direct-2`'s on an unclamped fill the floor leaves alone and different on a clamped one),
  `tests/test_evaluate_draw_floor.py` (the floored arms' bytes beside the unfloored ones) and
  `tests/test_evaluate_draw_runs.py` (E24's runs)
- Also pinned by: `tests/test_evaluate_draw_ablations.py` (each core ablation's bytes beside its
  development arm's and `bko-draw`'s, the fields `bko-draw-nomap` redraws, and `bko-draw-kb`'s
  refusal of a free field), `tests/test_generate_exclusive.py` (`bko-draw-noexclusive` differs from
  `bko-draw` on an exclusive field alone), `tests/test_evaluate_draw_ablation_runs.py` (E25's runs)
  and, with `--releases`, `tests/test_generate_draw_pinned.py` (`bko-draw-logic` draws the Synthea
  holdout E13's `bko-logic` refused)

## Reversal Conditions

A named comparator reads `below` on a registered confirmatory primary measure under section 11's
[control reading rule](../../RESEARCH.md#control-reading-rule), which registers none as
[E12](../../EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) records, so this cannot happen
until one is registered; or E1's registered `candidate` changes. For the composition: E23
reads `bko-direct-2`'s removed-cell recall as not non-inferior to `bko-direct`'s, or a part's target
as lost, on a frame it runs on; or either part's own entry is withdrawn. For the confirmatory
candidate: one of the six readings of E24's rule is withdrawn, or is superseded by one that does not
lie wholly above -0.0480.

## Related

- [E1 evaluation protocol](e1-evaluation-protocol.md)
- [Diabetes 130 subgroup removal design](diabetes-subgroup-removal-design.md)
- [BKB direct generation](bkb-direct-generation.md)
- [Diabetes groups frame](diabetes-groups-frame.md)
- [Synthea downstream design](synthea-downstream-design.md)
- [Free-field synthesis](free-field-synthesis.md)
- [Share-based quota](share-based-quota.md)
