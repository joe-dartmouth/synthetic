---
id: draw-ablations
title: Register bko-draw's core ablations and restate the arms in three tiers
status: ready
depends_on: --
blocks: draw-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate, research/bkb-direct-generation, research/no-mapping-ablation, research/logic-only-ablation, research/matched-knowledge-controls, research/free-field-synthesis, research/record-explainability
---

# Register bko-draw's core ablations and restate the arms in three tiers

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The variants are named settings of one sampler (`DrawSpec`, `src/bko/evaluate/direct_arms.py`),
each defined against `bko-direct`. A paper needs each part of `bko-draw` switched off alone, under
a name that says what is off.

## Scope

**In.**

- The core ablations, new arms, each `bko-draw`'s spec with the part named off:

  | Arm | Off | Spec | Coherent free fields | Twin: the arm whose bytes it draws |
  |---|---|---|---|---|
  | `bko-draw-base` | the hierarchy and the coherent free fields | `DEFAULT_SPEC` | no | `bko-direct` |
  | `bko-draw-nohier` | the `is_a` conditional draw | `DEFAULT_SPEC` | yes | `bko-coherent` |
  | `bko-draw-nocoherent` | the coherent free fields | `DrawSpec(hierarchy=20.0, reduced=True)` | no | `bko-hier-w`, on unclamped fills |
  | `bko-draw-nomap` | the mapping table | `DrawSpec(mapped=False)` | yes | none |
  | `bko-draw-logic` | the data prior on presence | `DrawSpec(presence=Presence.LOGIC)` | yes | none |
  | `bko-draw-kb` | donor records | `DrawSpec(presence=Presence.LOGIC, donors=False)` | no | `bko-kb` |

  `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-kb` also lose the `is_a` draw, so each one's
  contrast with `bko-draw` mixes two parts. `bko-draw-nomap` redraws the same free fields as
  `bko-draw`. `bko-draw-kb` runs on `diabetes-supported` alone.

  `bko-direct-2` gets no successor, and it is not `bko-draw`'s twin: the two draw the same bytes on
  unclamped fills alone, which the check against E23 of
  [E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)
  counts. ADR
  [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md) records each part
  that cannot be switched off alone, why, and what the arm does instead.
- `trace` of the closed coherent arms: `bko-draw-nomap` takes the facts of a spec that reads no
  concept and `bko-draw-logic` a logic spec's closed facts (`src/bko/evaluate/trace_perturb.py`
  refuses both shapes). A tree spec and pooled presence are still refused.
- The docs that name what changes: [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) (the `pairs` line
  and refusals, `trace`'s list of `DIRECT_ARMS` and its refusal of a perturbation arm that does not
  draw at shares), ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md) (Mechanism, the
  same refusal) and the `generate` and `evaluate` READMEs.
- RESEARCH section 11, Ablations and comparators, restated as three tiers, with one table of the
  old and new names, `bko-direct-2` beside `bko-draw` among them. The paper cites that table where
  it reads an old name's run:
  - core ablations: the table above;
  - matched controls: `bko-pool-random`, the permuted mapping, `label-bootstrap`, `prior-shift`,
    `eb-marginals` and `hb-marginals`. The first two are read on development data; the confirmatory
    registration holds the other four;
  - appendix variants: `bko-capped`, `bko-micro`, `bko-tree`, `bko-hier-0`, `bko-hier-closed`,
    `bko-direct-pram`, `bko-donor`, `bko-pool-all`, `bko-logic`, `bko-kb` and `bko-nomap`. They
    keep their code, names and development entries;
  - the section's other arms (`bko`, `bko-population`, `bko-frequency`, `bko-skeleton`,
    `row-resample`, `marginals`), the guidance levels and the comparators stay as it has them.
- The runs, as new `RUNS` entries at E24's settings: seeds 0 to 99, ten slices, quota rule
  `expected-size`, candidate `bko-draw`, comparators `bko-direct` and `none`, no replica,
  `REFERENCE` `bko-direct`:

  | Run | Experiment | Arms |
  |---|---|---|
  | `e25-groups-thin`, `e25-groups-empty` | E24's on `diabetes-groups` | `none`, `real`, `bko-direct`, `bko-draw`, the core arms less `bko-draw-kb` |
  | `e25-thin`, `e25-empty` | `e23-thin`'s and `e23-empty`'s | the same |
  | `e25-synthea` | `e23-synthea`'s | the same, less `bko-draw-logic` |
  | `e25-supported-thin`, `e25-supported-empty` | `diabetes-supported` at E6's removals | `none`, `real`, `bko-direct`, `bko-draw`, `bko-draw-kb` |

  `bko-draw-logic` is left out of the Synthea run because `bko-logic` stopped
  [E13](../docs/EVIDENCE.md#e13-control-arms-on-the-synthea-removal) there. The ablations do not run
  on `diabetes-codes-auto-local`, whose role is the cap's reading in E24.
  [`draw-results`](draw-results.md) runs them.
- Their `docs/EVIDENCE.md` entry, E25, at status `not yet run`, its Configuration holding the runs
  and the readings. The main, boosting and supported contrasts are on recall, scope
  `flagged-subgroups`, at 0.95. The part targets are counts:
  - main: `bko-draw` minus each of `bko-draw-nohier`, `bko-draw-nocoherent`, `bko-draw-nomap` and
    `bko-draw-logic` under the regression, one Holm family per run, less any contrast that is 0 by
    construction. `bko-draw-nocoherent` on Synthea is one, since that frame has no free field. The
    contrasts with `bko-draw-nomap` and `bko-draw-logic` read the named part and the `is_a` draw
    together;
  - the same contrasts under the boosting model, unadjusted;
  - part targets, each a family of 1: the narrow-without-broad count against `bko-draw-nohier`, and
    the total of the three coherence counts against `bko-draw-nocoherent`, on the Diabetes frames
    alone;
  - on the two `diabetes-supported` runs, `bko-draw` minus `bko-draw-kb`, a family of 1 per run.
    The entry states the prediction: `above`, since
    [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal) reads
    `bko-direct` minus `bko-kb` there at +0.318 [+0.222, +0.414] at 0.985 and +0.364
    [+0.330, +0.398] at 1.0. It expects half-widths near E19's 0.095 to 0.114 at 0.985. This
    contrast too mixes the donor records with the `is_a` draw;
  - beside, with no claim: flagged AUC-PR, flagged Brier, `truth` and `panel`;
  - each twin pair by sha256 equality, an integrity check with no contrast.

  An `inconclusive` contrast is never written as the part doing nothing. E25 decides nothing: the
  candidate rule is read in E24, and `bko-draw` minus `bko-draw-nohier` on `diabetes-groups` repeats
  E24's `bko-draw` minus `bko-coherent` on equal bytes.
- Reuse of what is recorded:
  - every existing entry is cited as it stands;
  - no comparator is fitted again. The comparators' runs hold `none`, `real`, `bko-direct`,
    `bko-direct-2` and the tool on E23's experiments (`src/bko/evaluate/runs_comparators.py`), or
    for TabPFN, a classifier, the four arms alone, so a new arm's TabPFN score is a new one;
  - a tool's contrast with `bko-direct-2` is not its contrast with `bko-draw` on E23's thin run,
    where 26 of `bko-direct-2`'s 100 fills clamp
    (`cat runs/e23-{1..10}/scores.log | rg -c 'clamped=0'` counts the 74 that do not). `bko-draw`
    and the core arms pair with the comparators' runs through their own E25 scores by
    `paired --against-run`, which `draw-results` runs. `bko-direct` is `bko-draw-base` there;
  - `truth`, `privacy`, `contradictions --rows`, `syntheval` and `panel` read a run's stored fills,
    so a later reading fits no generator again;
  - a core arm is scored inside its E25 run even where a recorded run holds its twin's bytes, so
    each contrast is read within one run.

**Out.**

- Any change to an existing arm's name, spec or draw, or to an existing `RUNS` entry's name or
  value. Stored scores and fills carry these names under identity checks, and a queue tag, a merge
  or a reading of a run in flight looks them up by name.

**Findings from planning.**

- A fill is seeded by its request's seed, not its arm's name (`src/bko/evaluate/coherent.py`,
  `src/bko/evaluate/filling.py`), so an arm at its twin's spec draws its twin's bytes.
- `DrawSpec` refuses `hierarchy` without the mapping table and at any presence but shares, so
  `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-kb` lose the `is_a` draw with their own part.
- `bko-draw-kb` cannot run on a frame with a free field. `donors=False` needs presence from logic,
  the coherent free fields are drawn from training records (ADR
  [`research/free-field-synthesis`](../docs/adr/research/free-field-synthesis.md)), and what is left
  is `bko-kb`'s spec, which refuses a frame with a free field (`bko.generate.knowledge_draw`). E19
  ran `bko-kb` on `diabetes-supported` alone for that reason, and `bko-draw-kb` follows it.
- `_check_draw` (`src/bko/evaluate/direct.py`) over the existing arms on the confirmatory frames,
  run on 2026-12-26 with no draw, refuses:
  - `bko-hier-0`, `bko-hier-w`, `bko-hier-closed` and `bko-direct-2` on all four: several narrow
    concepts on SUPPORT2, NHAMCS and ACS, no pair on PhysioNet 2012;
  - `bko-kb` on all four, for a free field: `num.co`, `ICUType`, `ETOHAB` and `COW`;
  - `bko-tree` on PhysioNet 2012, which has no tree field;
  - `bko-logic` on ACS, for a component of 13 concepts, above 12.

  The new arms add `bko-draw-kb` on all four and `bko-draw-logic` on ACS.

## Acceptance

- For each row of the table with a twin, a test holds the new arm's fill sha256 equal to the twin's
  on planted rows, unclamped for `bko-draw-nocoherent`, and each new arm's differs from `bko-draw`'s
  on rows where its part matters.
- A test holds the field tuple `bko-draw-nomap` redraws equal to `bko-draw`'s, a literal.
- `bko-draw-kb` refuses planted rows with a free field.
- On planted rows with a broad concept over several narrow ones, where `bko-hier-w` refuses,
  `bko-draw-nocoherent` draws.
- A `--releases` test is run and passes: `_check_draw` runs over every entry of `DIRECT_ARMS`, the
  existing arms and the new ones, on the four confirmatory frames, with no draw. The set of
  `(frame, arm)` pairs that refuse equals the literal set of Findings from planning, `bko-hier-w`'s
  and `bko-direct-2`'s included, each with its message.
- RESEARCH section 11 holds the three tiers and the one table of old and new names, and every arm of
  `DIRECT_ARMS` that Scope places in a tier is in it.
- Every reader that names the direct arms supports the new ones, `trace` of `bko-draw-nomap` and
  `bko-draw-logic` with `matches=true` among them.
- A test holds each new `RUNS` entry's arms, holdouts, removal and quota rule to literals, and the
  ones on E23's experiments equal to E23's runs in every `Experiment` field but the arms, the
  comparators and the candidate. Another holds each family's `REFERENCE` and planned queue jobs.
- E25's Configuration holds the runs, the readings, their Holm families and the prediction.
- The rules of [What every unit relies on](direct-index.md#what-every-unit-relies-on) for recorded
  runs and for a new run family hold, and the existing digests hold. The tests that change are:
  - the one that requires `trace` to refuse a logic spec;
  - the literals that list every arm, which gain the six;
  - `tests/_named_run_keys.py`, which lists every run name and gains the new ones;
  - `ADDED` in `tests/test_base_unchanged.py`, which gains this unit's keys and its layer's digest.
- The new runs are spliced before `**COMPARATOR_RUNS`, so `test_run_names_precede_p1_id` holds.
- `make check` passes.
