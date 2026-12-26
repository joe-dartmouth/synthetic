---
id: evaluate-confirmatory-registration
title: Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit
status: blocked
depends_on: draw-results
blocks: evaluate-confirmatory-results, paper-scarcity, concept-confirmatory-registration
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/confirmatory-dataset-selection, research/e1-evaluation-protocol, research/bko-direct-candidate, research/language-model-comparators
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
  - candidate `bko-draw`, once [`draw-results`](draw-results.md)'s candidate rule picks it.
    `bko-direct-2` refuses every confirmatory frame ([`draw-arm`](draw-arm.md)). ADR
    [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md)'s reversal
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
    whatever their development runs score. `bko-logic`, `hb-marginals` and `cuts` on ACS and
    `tabsyn` on NHAMCS are recorded not runnable, each with its reason
    ([`confirmatory-arm-limits`](confirmatory-arm-limits.md)). The reason `bko-logic` has on ACS
    holds for every arm that draws presence from logic, `bko-draw-logic` and `bko-draw-kb` too;
  - ablations the six core arms of [`draw-ablations`](draw-ablations.md), and the paid `bko` on
    SUPPORT2 and PhysioNet 2012 alone, at both fractions, in a run of its own per dataset and
    fraction, since the queue refuses a run with a paid arm. The core arms run in a family of their
    own per dataset, with `none`, `real` and `bko-draw`, so an ablation's refusal cannot stop the
    candidate's run. One that cannot plan on a frame, as `bko-draw-kb` on a frame with a free field,
    is recorded not runnable there;
  - the quota rule, named in each Configuration. `draw-arm`'s runs draw at `expected-size`, E12's
    and E13's at `fill-to`;
  - what a refusal or a fit that does not finish after the tag means: the run is recorded as it
    ended, and nothing registered changes. Each paid run's estimate and ceiling are registered, and
    a run its ceiling stops is resumed at a higher one only on the user's word, given before its
    scores are read;
  - two fractions per cell: 1.0, and the thin fraction the count filter gives, as E6 has `empty`
    and `thin`. 1.0 runs first and is read first. At 1.0 the cell is missing, a question of
    identification; at the thin fraction it is scarce, a question of estimation;
  - the comparators outside the lock (ARF, ForestDiffusion, TabSyn, CuTS, GReaT, REaLTabFormer and
    TabPFN) at 1.0 alone. The thin run holds the free BKO arms, the matched controls and the
    baselines in the lock, so each tool still fits once per holdout and dataset;
  - the appendix variants `draw-ablations` lists, in a run family of their own per dataset, on the
    same holdouts, outside the Holm family, descriptive, each read against `bko-draw-base`. A
    refusal then ends that family alone. A variant that cannot draw on a frame is recorded not
    runnable.
- The removed cells, each the label-1 cell with the most training records among those that pass the
  count filter of ADR `research/confirmatory-dataset-selection`, ties in grid order, with the
  registered cutoff at the training split's prevalence, and recorded with that split's sha256 and
  the command that derives it. That ADR is revised for the rule and for NHANES, which the count
  filter excludes, and RESEARCH sections 6 and 11 with it.
- In [`docs/RESEARCH.md`](../docs/RESEARCH.md) section 11:
  - the primary endpoint: none, as
    [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) records, so the
    control reading rule registers no superiority hypothesis and no primary contrast, and the run
    reports equivalence, privacy and attribution readings, as the rule says;
  - Holm's correction across the comparators and the three health datasets, saying whether each
    fraction is a family of its own, as E19's are, with its registry
    entry in [`docs/literature.md`](../docs/literature.md); ACS PUMS is a separate exploratory
    family outside it;
  - the equivalence margin;
  - the holdout count, derived from E6's interval widths
    ([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e6-diabetes-130-subgroup-removal)).
- The [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) Configurations.
- `tests/test_unrun_frames.py` loses each dataset this unit's `RUNS` entries read, and is deleted
  once it names none. Three frames changed under their own names, read at tag `run/d1-15`: ADR
  [`research/support2-frame`](../docs/adr/research/support2-frame.md) records SUPPORT2's zero
  rule and its tertiles over the kept records, ADR
  [`research/nhanes-frame`](../docs/adr/research/nhanes-frame.md) NHANES's `BMXBMI` tertiles
  over the kept records, and ADR
  [`research/physionet2012-frame`](../docs/adr/research/physionet2012-frame.md) PhysioNet 2012's
  zero rule and `map_min` over `MAP` and `NIMAP` together. The exception of `direct-index.md`,
  What every unit relies on, ends with this unit's entries.
- The tag, annotated and unsigned, pushed to origin.
- ADR [`research/e1-evaluation-protocol`](../docs/adr/research/e1-evaluation-protocol.md) revised
  in place.

**Out.**

- Any score, rehearsal or fit on a confirmatory dataset.
- Any change after the tag.

**Findings from planning.**

- Decided by the user, each before any score on a confirmatory dataset:
  - The registration does not wait for [`paper-baselines-results`](paper-baselines-results.md). The
    endpoint, margin, holdout count and cells read none of B4's, B5's or B6's figures, and neither
    does the comparator set. ADR
    [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)'s
    last reversal condition names this registration and is revised with it.
  - The removed-cell rule. Grid order over both labels picks a label-0 cell on every dataset, and
    removed-cell recall, which reads label-1 records, does not measure its removal. The ADR says the
    rule changed after the training counts were read.
  - The unsigned tag. The repository is public and an unsigned tag can be moved, so the pull request
    that registers the runs, or the results entry, records the tag object's sha and its commit.
  - The arms recorded not runnable.
  - The paid `bko` ablation on two datasets, provided the data may be sent to a remote model. Both
    are open data under no agreement, and ADR `research/confirmatory-dataset-selection` reads their
    terms as admitting the arm; ICPSR's separate terms for SUPPORT2 are unopened. The arm sends no
    whole record. It does send each numeric field's training minimum and maximum, which are single
    patients' values, with quartiles, counts and concept shares. NHAMCS and ACS are left out for
    cost and for the size of the code lists their reply schema would hold, which is untested. Each
    launch waits for the user's word.
- Decided by the user: the paid `bko` runs at both fractions, on the cheapest and weakest generator,
  such as Haiku, or on a self-hosted model on one of the Linux machines.
- Of those two, the unit registers `claude-haiku-5-5`, `bko.generate.messages.SETTINGS`' model and
  the cheapest API model of `bko.generate.spend.PRICES`. On UCI Heart Disease the local Gemma with
  thinking off reads lower replica fidelity than it and no clear difference in prediction
  ([G6](../docs/EVIDENCE.md#g6-generator-model)).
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
- The health cells hold fewer test positives than E6's 317, about a quarter of the training counts
  above, so their intervals may be wider than the margin and read inconclusive.
- Its comparator set holds the four matched controls `label-bootstrap`, `prior-shift`,
  `hb-marginals` and `eb-marginals` and every arm the three comparator units build.
  [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision carries
  `hb-marginals` and `eb-marginals` forward beside E12's two, a choice made after E19's data were
  read; the matched-control reading calls E19's secondaries descriptive.
- NVD and VCDB are not registered by it: [RESEARCH section 11](../docs/RESEARCH.md#data) reads
  them as exploratory non-health families, each outside the health family and apart from ACS
  PUMS.

## Acceptance

- The registered comparators at 1.0 include every arm the three comparator units build, but for an
  arm recorded not runnable on that dataset.
- A test constructs every confirmatory `NamedRun` (`bko.evaluate.named_run`) in
  `bko.evaluate.named_runs.RUNS`, and holds the full list of their names, and each one's dataset,
  candidate, arms, holdout seeds, quota rule, cell, removal fraction and cutoff, equal to literal
  values, with the model and spend ceiling of each paid one.
- `git ls-remote origin 'refs/tags/<tag>' 'refs/tags/<tag>^{}'` prints two lines, which an annotated
  tag alone does, and the `^{}` sha is the commit each Configuration names.
- `make check` passes.
