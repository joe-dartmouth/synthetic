---
id: evaluate-confirmatory-registration
title: Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit
status: ready
depends_on: --
blocks: evaluate-confirmatory-results, paper-scarcity, concept-confirmatory-registration
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/confirmatory-dataset-selection, research/e1-evaluation-protocol, research/bko-direct-candidate, research/tree-ensemble-comparators, research/modern-comparators, research/language-model-comparators, research/paired-contrast-reading
---

# Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The confirmatory run is evidence only if the method, the comparators, the criteria and the
readings are fixed before any score exists on the new datasets.

## Scope

**In.**

- Confirmatory `RUNS` entries per new dataset, the three health datasets SUPPORT2, the
  PhysioNet/CinC Challenge 2012 set and NHAMCS 2022 ED, framed by ADRs
  [`research/support2-frame`](../docs/adr/research/support2-frame.md),
  [`research/physionet2012-frame`](../docs/adr/research/physionet2012-frame.md) and
  [`research/nhamcs-frame`](../docs/adr/research/nhamcs-frame.md), and ACS PUMS, framed by ADR
  [`research/acs-frame`](../docs/adr/research/acs-frame.md), a separate exploratory family:
  - 100 holdouts, seeds 0 to 99, for `bko-draw`, the controls, the baselines in the lock, ARF and
    TabPFN; holdouts 0 to 9 for ForestDiffusion, TabSyn, CuTS, GReaT and REaLTabFormer, the tiers
    `src/bko/evaluate/runs_comparators.py` holds;
  - candidate `bko-draw`, which the rule of
    [E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)
    names (ADR [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md)).
    `bko-direct-2` refuses every confirmatory frame (ADR
    [`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Rationale).
    ADR [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md)'s reversal
    condition, a named comparator `below` on the confirmatory primary measure, cannot be read
    while E12's endpoint is none;
  - comparators `METHOD_ARMS` (`bko.evaluate.experiment`), `bayes-net`, `tabddpm`,
    `label-bootstrap` and `prior-shift`, the two controls
    [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) records in the `below`
    branch ([E13](../docs/EVIDENCE.md#e13-control-arms-on-the-synthea-removal) records none there),
    and `hb-marginals` and `eb-marginals`, the two controls
    [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision
    carries forward, chosen after its data were read.
    This is how the control reading rule's `below` branch is applied: `bko-nomap` reads
    `equivalent` or `inconclusive` in E12 and E13, never `below`, so it is no comparator. The
    comparators also hold the tree-ensemble arms `arf` and `forest-diffusion` (ADR
    [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)),
    the arms `tabsyn` and `cuts` and the classifier `tabpfn` (ADR
    [`research/modern-comparators`](../docs/adr/research/modern-comparators.md)), and the arms
    `great` and `realtabformer` (ADR
    [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)),
    whatever their development runs score. `gaussian-copula` and `cart` are no comparators;
  - the arms recorded not runnable, each with its reason, in one mapping beside the runs,
    `NOT_RUNNABLE`. Until the code holds it, this list is its home:
    - the direct arms that refuse a frame when `_check_draw` (`src/bko/evaluate/direct.py`) plans
      them, with no draw. A `--releases` test of `tests/test_generate_draw_pinned.py` holds the pairs
      and their messages:
      - `bko-hier-0`, `bko-hier-w`, `bko-hier-closed` and `bko-direct-2` on all four: several narrow
        concepts on SUPPORT2, NHAMCS and ACS, no pair on PhysioNet 2012;
      - `bko-kb` and `bko-draw-kb` on all four, for a free field: `num.co` on SUPPORT2, `ICUType` on
        PhysioNet 2012, `ETOHAB` on NHAMCS and `COW` on ACS;
      - `bko-tree` on PhysioNet 2012, which has no tree field;
      - `bko-logic` and `bko-draw-logic` on ACS, for a component of 13 concepts, above 12;
    - `hb-marginals` and `cuts` on ACS and `tabsyn` on NHAMCS, whose limits
      [`confirmatory-arm-limits`](confirmatory-arm-limits.md) holds;
  - ablations: the core ablations of [RESEARCH section
    11](../docs/RESEARCH.md#ablations-and-comparators), and the paid `bko` on SUPPORT2 and PhysioNet
    2012 alone, at both fractions, in a run of its own per dataset and fraction, since the queue
    refuses a run with a paid arm. The core arms run in a family of their own per dataset, with
    `none`, `real` and `bko-draw`, so an ablation's refusal cannot stop the candidate's run. One
    that cannot plan on a frame is left out there. `bko-draw-noexclusive` runs on SUPPORT2 and ACS,
    the frames with an exclusive field (ADR
    [`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Decision 15),
    and is left out on NHAMCS and PhysioNet 2012, where its fill is `bko-draw`'s bytes.
    `bko-draw-nofloor` runs at the thin fraction alone, since at 1.0, in a run that flags the
    emptied cell alone, its fill is `bko-draw`'s bytes;
  - the quota rule `expected-size`, named in each Configuration, as E24's and E25's runs draw. E12's
    and E13's draw at `fill-to`;
  - what a run that stops after the tag means. A free run stopped by a cause outside the code
    (power, a reboot, a killed process, the semaphore limit) is resumed with the identical command
    until it completes or the code refuses. A resume deletes the job's stage
    (`src/bko/evaluate/queue_runner.py:170-181`), so before any resume the queue runner's log is
    kept and the failed job's stage logs are copied out. The entry lists each stop, its cause and
    each resume, and cites the runner log by sha256. A refusal or a fit failure the code raises is
    final: the run is recorded as it ended, and nothing registered changes. A run that does not
    finish its holdouts gives no contrast and counts in its family at p = 1;
  - each paid run's arms, `none`, `real`, `bko-draw` and `bko`, with `REFERENCE` `bko-draw`, so its
    contrast is read within the run;
  - each paid run's model, estimate and ceiling, under the [Spend rule](experiments-index.md#spend).
    The estimate is the tokens per requested row, times the model's rates in
    `bko.generate.spend.PRICES`, times the `expected-size` rows per holdout, times 100. It is
    recomputed when `SETTINGS.model` or its `PRICES` row changes. The tokens are those `bko`'s gap
    fills billed in E6's two reruns, with no cache write or read:

    | E6's run | Folders | Input tokens per row | Output tokens per row |
    |---|---|---|---|
    | thin | `runs/e6-25` to `runs/e6-34` | 285.9 | 590.4 |
    | 1.0 | `runs/e6-35` to `runs/e6-44` | 393.8 | 599.5 |

    They were derived on 2026-12-27: sum `usage` over the `reply` lines of each `calls.jsonl` whose
    `call` lies in the `calls` range of an `arm=bko` `arm` line of the same folder's `scores.log`,
    then divide by the rows requested, 1,250 and 1,269 per fill over 100 holdouts. At
    `claude-haiku-5-5`'s rates the sums give 40.47 USD and 43.03 USD. A run takes the figures of its
    own kind of removal, thin or 1.0. The ceiling is 1.25 times the estimate. The Configuration says
    what the rate cannot carry: prompt size, and decode, validity and retry rates on those frames. A
    run its ceiling stops is resumed at a higher one only on the user's word, given before anyone
    opens its scores;
  - two fractions per cell: 1.0, and the thin fraction the count filter gives, as E6 has `empty`
    and `thin`. 1.0 runs first and is read first. At 1.0 the cell is missing, a question of
    identification; at the thin fraction it is scarce, a question of estimation;
  - the comparators outside the lock (ARF, ForestDiffusion, TabSyn, CuTS, GReaT, REaLTabFormer and
    TabPFN) at 1.0 alone. The thin run holds the free BKO arms, the matched controls and the
    baselines in the lock, so each tool still fits once per holdout and dataset;
  - the appendix variants RESEARCH section 11 lists, in a run family of their own per dataset, on
    the same holdouts, outside the Holm family, descriptive, each read against `bko-draw-base`. A
    refusal then ends that family alone. A variant that cannot draw on a frame is recorded not
    runnable.
- The removed cells, each the label-1 cell with the most training records among those that pass the
  count filter of ADR `research/confirmatory-dataset-selection`, ties in grid order, with the
  registered cutoff at the training split's prevalence, and recorded with that split's sha256. A new
  command, `python -m bko.evaluate cell <dataset>`, prints them and fits, draws and scores nothing.
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation) and `AGENTS.md` document it.
  That ADR is revised for the rule and for NHANES, which the count filter excludes, and RESEARCH
  sections 6 and 11 with it.
- In [`docs/RESEARCH.md`](../docs/RESEARCH.md) section 11:
  - the primary endpoint: none, as
    [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) records, so the
    control reading rule registers no superiority hypothesis and no primary contrast, and the run
    reports equivalence, privacy and attribution readings, as the rule says;
  - the equivalence margin, 0.0480, the
    [control reading rule](../docs/RESEARCH.md#control-reading-rule)'s, not widened;
  - the holdout counts above, and why more holdouts cannot buy precision: the corrected variance
    factor is `1/J + n2/n1` (ADR `research/e1-evaluation-protocol`), so 100 holdouts sit near its
    floor;
  - the predicted half-widths, each development one cited to its `paired.csv`, so the `inconclusive`
    readings that are likely are stated before the run;
  - the families, sizes and decision table of Registered readings, with Holm's registry entry in
    [`docs/literature.md`](../docs/literature.md). Section 11 is the table's home, and this unit
    holds it only until it lands there;
  - the rules above for a run that stops, and for a paid one.
- `paired --holm-size N`, which counts a family's absent contrasts at p = 1, so a stopped or refused
  run cannot shrink its family. A size below the count of defined p values, `--holm-with` files
  included, is refused. The command logs `paired holm-size size=%d defined=%d`, and `family=` on its
  `paired` line prints the size in use. `docs/DEVELOPMENT.md`, `AGENTS.md` and ADR
  [`research/paired-contrast-reading`](../docs/adr/research/paired-contrast-reading.md) document it.
- The [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) Configurations at `not yet run`: E26 the health
  family and E27 ACS. Each names the tag, and lists its readings by name, so a reading outside the
  list is exploratory when reported.
- `tests/test_unrun_frames.py` loses SUPPORT2 and PhysioNet 2012, which this unit's `RUNS` entries
  read, and stays with NHANES alone. Three frames changed under their own names, read at tag
  `run/d1-15`: ADR [`research/support2-frame`](../docs/adr/research/support2-frame.md) records
  SUPPORT2's zero rule and its tertiles over the kept records, ADR
  [`research/nhanes-frame`](../docs/adr/research/nhanes-frame.md) NHANES's `BMXBMI` tertiles over
  the kept records, and ADR
  [`research/physionet2012-frame`](../docs/adr/research/physionet2012-frame.md) PhysioNet 2012's
  zero rule and `map_min` over `MAP` and `NIMAP` together. The exception of `direct-index.md`, What
  every unit relies on, ends for the two with this unit's entries.
- A pause before the merge. The user reads the values, the run list, the families with their sizes,
  the decision table, the predicted half-widths, the not-runnable list, the paid estimates and
  ceilings, an estimate of each tool's fit time per dataset, and each choice made in planning
  that Findings from planning lists, then gives the word to merge and tag.
- The tag `registration/confirmatory`, annotated and unsigned, cut on the pull request's squash
  commit and pushed to origin. A comment on the pull request records the tag object's sha, the
  commit and the output of `git ls-remote`.
- ADR [`research/e1-evaluation-protocol`](../docs/adr/research/e1-evaluation-protocol.md) revised
  in place.

**Registered readings.** Every contrast is on recall, scope `flagged-subgroups`, source `augmented`,
at 0.95, over the run's registered holdouts. A run whose `scores.log` flags a cell beside the
removed one is reported with its scope named and makes no `above` reading.

| Family | Contrasts | Size | Correction |
|---|---|---|---|
| Comparators, health, 1.0 | `bko-draw` minus each of `none`, `class-weight`, `smote`, `adasyn`, `ctgan`, `tvae`, `bayes-net`, `tabddpm`, `label-bootstrap`, `prior-shift`, `hb-marginals`, `eb-marginals`, `arf`, `forest-diffusion`, `tabsyn`, `cuts`, `great`, `realtabformer`: 18 on SUPPORT2, 18 on PhysioNet 2012, 17 on NHAMCS, which has no `tabsyn` | 53 | Holm |
| Comparators, health, thin | `bko-draw` minus each of the first 12 above, per dataset | 36 | Holm |
| TabPFN, health, 1.0 | `bko-draw` minus `none` on `recall-tabpfn`, per dataset | 3 | Holm |
| Core ablations, per dataset, 1.0 | `bko-draw` minus each of `bko-draw-base`, `bko-draw-nohier`, `bko-draw-nocoherent`, `bko-draw-nomap` and `bko-draw-logic` on SUPPORT2 and NHAMCS, and on SUPPORT2 `bko-draw-noexclusive` too; minus `bko-draw-base`, `bko-draw-nomap` and `bko-draw-logic` on PhysioNet 2012 | 6 on SUPPORT2, 5 on NHAMCS, 3 on PhysioNet 2012 | Holm |
| Core ablations, per dataset, thin | on SUPPORT2 and NHAMCS the dataset's contrasts above and `bko-draw-nofloor`; on PhysioNet 2012 `bko-draw-base`, `bko-draw-nocoherent`, `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-nofloor` | 7 on SUPPORT2, 6 on NHAMCS, 5 on PhysioNet 2012 | Holm |
| Paid, per fraction | `bko-draw` minus `bko` on SUPPORT2 and PhysioNet 2012 | 2 | Holm; a run not launched counts at p = 1 here and nowhere else |
| ACS, 1.0 | `bko-draw` minus each of the 18 less `hb-marginals` and `cuts` | 16 | Holm, exploratory |
| ACS, thin | `bko-draw` minus each of the 12 less `hb-marginals` | 11 | Holm, exploratory |
| ACS core ablations, 1.0 | `bko-draw` minus `bko-draw-base`, `bko-draw-nocoherent`, `bko-draw-nomap` and `bko-draw-noexclusive` | 4 | Holm, exploratory |
| ACS core ablations, thin | `bko-draw` minus the four above and `bko-draw-nofloor` | 5 | Holm, exploratory |
| Outside every family | `bko-draw` minus `real`; `bko-draw-base` minus each appendix variant; ACS's TabPFN contrast; every boosting, AUC-PR and Brier contrast | none | none, descriptive |

`none` is a comparator; `real` is the oracle and is not. On PhysioNet 2012 and ACS no pair is kept,
so `bko-draw` draws `bko-draw-nohier`'s bytes there, both under the donor floor and both with the
exclusive draw: `bko-draw` minus `bko-draw-nohier` is 0 by construction and enters no family. On
NHAMCS and PhysioNet 2012 no field is exclusive, so `bko-draw` minus `bko-draw-noexclusive` is 0 by
construction and enters no family.

On PhysioNet 2012 `bko-draw-nocoherent` is the floored draw with no free field redrawn. At 1.0, in a
run that flags the emptied cell alone, the floor changes no pick, and it draws `bko-draw-base`'s
bytes, so its contrast repeats `bko-draw-base`'s and enters no family. At the thin fraction the
thinned cell keeps 5 to 19 training records by construction of the `cell` command's count filter
(ADR
[`research/confirmatory-dataset-selection`](../docs/adr/research/confirmatory-dataset-selection.md)),
under the floor of 20 both for the matching records a pick reads and for the total the redraw
counts, so it differs from `bko-draw-base` by the floor and both contrasts enter: the one with
`bko-draw-nocoherent` reads the coherent free fields alone, their redraw floor among them, and the
one with `bko-draw-base` reads them and the floor together.

On ACS `bko-draw-nocoherent` also draws `OCCP` as one category, which `bko-draw-base` does not, so
the two differ at both fractions and both contrasts enter both families. The one with
`bko-draw-nocoherent` reads the coherent free fields alone, as above. The one with `bko-draw-base`
reads them and the exclusive draw together at 1.0, and the floor too at the thin fraction. The one
with `bko-draw-noexclusive` reads the exclusive draw alone.

**How a family's `p_holm` is read.** In two passes:

1. one `paired` invocation per run of the family, with no `--holm-with`, writes each contrast's `p`;
2. one invocation per run, with `--holm-with` naming every other first-pass file of the family and
   `--holm-size` at the size above, writes its `p_holm`.

Only the second pass's `p_holm` is cited. Each second-pass log's `paired holm-size` line shows the
same `defined`.

Each model's interval takes the control reading rule's branch, and the two combine as that rule
combines a contrast within one run:

| Regression \ boosting | above | equivalent | inconclusive | below |
|---|---|---|---|---|
| above | above | inconclusive | inconclusive | below |
| equivalent | inconclusive | equivalent | inconclusive | below |
| inconclusive | inconclusive | inconclusive | inconclusive | below |
| below | below | below | below | below |

A combined `above` in a Holm family stands only with the regression contrast's `p_holm` below 0.05.
It is otherwise written `inconclusive (above before correction)`. `below` and `equivalent` stand
unadjusted, with `p_holm` printed beside, so no correction hides a reading against the candidate.
With no primary endpoint, an `above` is a secondary reading for its dataset, fraction and
comparator, never the paper's claim.

Beside them, with no claim:

- flagged AUC-PR and flagged Brier under both models, branched `above`, `below` or `inconclusive`
  with no margin, the two swapped for Brier;
- `privacy` at 0.95, each arm against its family's `REFERENCE` per scope, unadjusted and with no
  verdict: `bko-draw`, or `bko-draw-base` for the appendix variants. Its measures are membership
  inference, NNDR, distance to closest record, the field-group match attack and donor reuse;
- `attribution` over a `trace` of `bko-draw`'s fill at holdout 0 of each main run;
- `truth`, `representativeness`, `contradictions --rows` and `panel`.

**Out.**

- Any score, rehearsal, fit or draw on a confirmatory dataset.
- Any change after the tag.

**Findings from planning.**

- Decided by the user, each before any score on a confirmatory dataset:
  - The registration does not wait for the comparators' results,
    [B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
    [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
    and
    [B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals).
    The endpoint, margin, holdout count and cells read none of their figures, and neither does the
    comparator set. ADR
    [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)'s
    last reversal condition names this registration and is revised with it.
  - The removed-cell rule. Grid order over both labels picks a label-0 cell on every dataset, and
    removed-cell recall, which reads label-1 records, does not measure its removal. The ADR says the
    rule changed after the training counts were read.
  - The unsigned tag. The repository is public and an unsigned tag can be moved, so a comment on the
    pull request records the tag object's sha and its commit, and the entries of
    [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md) repeat them.
  - 100 holdouts; the margin 0.0480, unchanged; one Holm family per removal fraction across the
    comparators and the three health datasets; the slow tools at their 10-holdout tier; one pause
    before the merge and tag.
  - The four arms of [`confirmatory-arm-limits`](confirmatory-arm-limits.md) recorded not runnable.
  - The paid `bko` ablation on two datasets, provided the data may be sent to a remote model. Both
    are open data under no agreement, and ADR `research/confirmatory-dataset-selection` reads their
    terms as admitting the arm; ICPSR's separate terms for SUPPORT2 are unopened. The arm sends no
    whole record. It does send each numeric field's training minimum and maximum, which are single
    patients' values, with quartiles, counts and concept shares. NHAMCS and ACS are left out for
    cost and for the size of the code lists their reply schema would hold, which is untested. Each
    launch waits for the user's word.
- Decided by the user: the paid `bko` runs at both fractions, on the cheapest and weakest generator,
  such as Haiku, or on a self-hosted model on one of the Linux machines.
- Chosen in planning, not by the user, and shown at the pause:
  - the longer not-runnable list, which adds the arms that refuse by design, computed on 2026-12-26;
  - the TabPFN, core ablation and paid families, and their sizes;
  - `below` reported unadjusted;
  - an absent contrast counted at p = 1, and `--holm-size`;
  - the ceiling's factor of 1.25;
  - leaving out `gaussian-copula` and `cart`.
- Of the user's two generators, the unit registers `claude-haiku-5-5`,
  `bko.generate.messages.SETTINGS`' model and the cheapest API model of `bko.generate.spend.PRICES`.
  On UCI Heart Disease the local Gemma with thinking off reads lower replica fidelity than it and no
  clear difference in prediction ([G6](../docs/EVIDENCE.md#g6-generator-model)).
- At the thin fraction the paid `bko` also sends findings read from the removed cell's own kept
  records, 5 to 19 patients: which mapped concepts they show or lack (`bko.generate.guidance`). At
  1.0 the cell holds no record. Each launch request says so.
- Full removal alone cannot show an ontology gain here. Every removed cell is an age band, a sex and
  a label (`Removal.cell`, a `Stratum`, `src/bko/evaluate/experiment.py`), and the ontology says
  nothing about age or sex. At 1.0 `bko-direct` takes every concept share from the label group, and
  on E6's frame it draws `bko-nomap`'s distribution (ADR
  [`research/no-mapping-ablation`](../docs/adr/research/no-mapping-ablation.md), Consequences). At
  1.0 [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) and
  [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal) read
  `bko-direct` `above` no data-only control.
- The thin run is where E12's control finding can replicate in full: at 0.985 `label-bootstrap` and
  `prior-shift` lead on every measure under both models, at 1.0 on some, and E19's primary contrast
  was read at 0.985.
- `e20-thin` stopped on `bko-capped`'s refusal at holdout 49
  ([E20](../docs/EVIDENCE.md#e20-microaggregated-count-fields-on-the-diabetes-130-removal)), which
  is why the appendix variants run apart.
- The cells that rule picks, with the thin fraction and the cutoff the count filter gives:
  - SUPPORT2 `(65-79, male, 1)`, 420 training records, 0.953, 0.2591;
  - PhysioNet 2012 `(65-79, male, 1)`, 256, 0.922, 0.1422;
  - NHAMCS `(>=65, female, 1)`, 408, 0.951, 0.1324;
  - ACS `(30-44, male, 1)`, 3,674, 0.995, 0.5852.
- NHANES leaves the confirmatory set by the count filter: `(<40, female, 1)` holds 10 training
  records and `(<40, male, 1)` 9, and every cell but the removed one must hold 20.
- The health cells hold 64 to 105 test label-1 records, about a quarter of the training counts
  above, against E6's 317, so their intervals may be wider than the margin and read inconclusive.
  Scaling a development half-width by the test count held for a contrast with `none` and failed
  between two arms, so no point prediction is registered.
- Its comparator set holds the four matched controls `label-bootstrap`, `prior-shift`,
  `hb-marginals` and `eb-marginals` and every arm of the three comparator ADRs:
  `research/tree-ensemble-comparators`, `research/modern-comparators` and
  `research/language-model-comparators`.
  [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision
  carries `hb-marginals` and `eb-marginals` forward beside E12's two, a choice made after E19's data
  were read; the matched-control reading calls E19's secondaries descriptive.
- NVD and VCDB are not registered by it: [RESEARCH section 11](../docs/RESEARCH.md#data) reads
  them as exploratory non-health families, each outside the health family and apart from ACS
  PUMS.

## Acceptance

- The registered comparators at 1.0 include every arm of ADRs `research/tree-ensemble-comparators`,
  `research/modern-comparators` and `research/language-model-comparators`, but for an arm recorded
  not runnable on that dataset.
- A test constructs every confirmatory `NamedRun` (`bko.evaluate.named_run`) in
  `bko.evaluate.named_runs.RUNS`, and holds the full list of their names, and each one's dataset,
  candidate, arms, holdout seeds, quota rule, cell, removal fraction and cutoff, equal to literal
  values, with the model and spend ceiling of each paid one.
- No thin run holds a tool outside the lock, and no family's arms hold an arm recorded not runnable
  on that dataset. A test holds the registered arms and the not-runnable mapping together equal to
  the full set, per dataset:
  - the full set is the comparators, the core ablations, `bko-draw-noexclusive` among them on
    SUPPORT2 and ACS alone, the appendix variants and, on SUPPORT2 and PhysioNet 2012, the paid
    `bko`, plus `bko-direct-2` and `bko-hier-w`. Those two are recorded not runnable because ADR
    `research/bko-direct-candidate` and E23 name them;
  - `bko-direct`, `bko-coherent` and `bko-pool-random` are in no confirmatory list and outside the
    set. So are `gaussian-copula`, `cart` and the paid `bko` on NHAMCS and ACS.
- A test holds each Holm family's contrasts to a literal list and to the size above, each contrast's
  two arms arms of its run and none of them 0 by construction. Another holds each family's
  `REFERENCE` and planned queue jobs, and the TabPFN families in `EXTRA` (`bko.evaluate.panel`), as
  the index rule **A new run family registers what its readings look up** ([What every unit relies
  on](direct-index.md#what-every-unit-relies-on)) requires.
- A gate test holds the `cell` command on planted counts: the pick, a tie broken in grid order, the
  count filter and the thin fraction. A `--releases` test is run and passes: it holds the command's
  output on the four datasets to the cells, counts, fractions and cutoffs above, with each split's
  sha256.
- Tests hold `paired --holm-size` to literal values, equal to Holm over the family padded with ones,
  show it refuses a size below the defined count, and hold its log line and `family=`.
- `tests/_named_run_keys.py`, which lists every run name, gains the new ones, and `ADDED` in
  `tests/test_base_unchanged.py` gains this unit's keys and its layer's digest. The new runs are
  spliced before `**COMPARATOR_RUNS`, so `test_run_names_precede_p1_id` holds.
- `tests/test_unrun_frames.py` names NHANES alone.
- `git ls-remote origin 'refs/tags/registration/confirmatory' 'refs/tags/registration/confirmatory^{}'`
  prints two lines, which an annotated tag alone does, and the `^{}` sha is the squash commit the
  pull request's comment records. Each Configuration names the tag.
- `make check` passes.
