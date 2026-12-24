---
id: evaluate-confirmatory-registration
title: Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit
status: blocked
depends_on: direct-three-results
blocks: evaluate-confirmatory-results, paper-scarcity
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
  - candidate the arm [`direct-three-results`](direct-three-results.md) names. `bko-direct-2`
    refuses every confirmatory frame ([`direct-three-arm`](direct-three-arm.md)). `bko-direct` is an
    ablation arm. ADR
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
    `equivalent` or `inconclusive` in E12 and E13, never `below`, so it stays an ablation. The
    comparators also hold the tree-ensemble arms `arf` and `forest-diffusion` (ADR
    [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)),
    the arms `tabsyn` and `cuts` and the classifier `tabpfn` (ADR
    [`research/modern-comparators`](../docs/adr/research/modern-comparators.md)), and the arms
    `great` and `realtabformer` (ADR
    [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)),
    whatever their development runs score. `bko-logic`, `hb-marginals` and `cuts` on ACS and
    `tabsyn` on NHAMCS are recorded not runnable, each with its reason
    ([`confirmatory-arm-limits`](confirmatory-arm-limits.md));
  - ablations `bko-nomap` and `bko-logic`, whose draw widens as `bko-direct`'s does (ADR
    `research/logic-only-ablation`), and the paid `bko` on SUPPORT2 and PhysioNet 2012 alone.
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
  - Holm's correction across the comparators and the three health datasets, with its registry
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
- The cells that rule picks, with the removal fraction and cutoff the count filter gives:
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

- The registered comparators include every arm the three comparator units build, but for an arm
  recorded not runnable on that dataset.
- A test constructs every confirmatory `NamedRun` (`bko.evaluate.named_run`) in
  `bko.evaluate.named_runs.RUNS`, and holds its candidate, cell, removal fraction and cutoff equal
  to literal values.
- `git ls-remote origin 'refs/tags/<tag>' 'refs/tags/<tag>^{}'` prints two lines, which an annotated
  tag alone does, and the `^{}` sha is the commit each Configuration names.
- `make check` passes.
