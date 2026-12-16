---
id: evaluate-confirmatory-registration
title: Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit
status: blocked
depends_on: evaluate-composite-dev-results, paper-baselines-results
blocks: evaluate-confirmatory-results, paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Register the confirmatory runs, endpoint and contrasts on the new datasets and tag the commit

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The confirmatory run is evidence only if the method, the comparators, the criteria and the
readings are fixed before any score exists on the new datasets.

## Scope

**In.**

- Confirmatory `RUNS` entries per new dataset, the four health datasets of
  [`docs/RESEARCH.md`](../docs/RESEARCH.md) section 11 (SUPPORT2, NHANES, the PhysioNet/CinC
  Challenge 2012 set and NHAMCS 2022 ED, framed by ADRs
  [`research/support2-frame`](../docs/adr/research/support2-frame.md),
  [`research/nhanes-frame`](../docs/adr/research/nhanes-frame.md),
  [`research/physionet2012-frame`](../docs/adr/research/physionet2012-frame.md) and
  [`research/nhamcs-frame`](../docs/adr/research/nhamcs-frame.md)) and ACS PUMS, framed by ADR
  [`research/acs-frame`](../docs/adr/research/acs-frame.md), a separate exploratory family:
  - candidate from unit [`evaluate-composite-dev-results`](evaluate-composite-dev-results.md).
    When that unit reports the composite failing the non-inferiority margin, `bko-direct` is
    candidate and `bko-direct-2` an ablation arm. Otherwise `bko-direct-2` is candidate and
    `bko-direct` an ablation arm. ADR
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
    each read in [`paper-baselines-results`](paper-baselines-results.md), `great` and
    `realtabformer` from slice `a` of their `empty` and `synthea` runs;
  - ablations `bko-nomap`, `bko-logic`, and `bko` where the
    dataset's agreement permits sending records. Pay
    `cleanup:generate/logic-draw-refuses-sparse-cell` or drop `bko-logic` before the tag.
- The removed cells, each picked from its dataset's training split by the count filter and grid
  order of ADR `research/confirmatory-dataset-selection`, with the registered cutoff at the training
  split's prevalence, and recorded with that split's sha256. A dataset on which no cell passes is
  excluded and that ADR revised before the tag.
- In [`docs/RESEARCH.md`](../docs/RESEARCH.md) section 11:
  - the primary endpoint: none, as
    [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) records, so the
    control reading rule registers no superiority hypothesis and no primary contrast, and the run
    reports equivalence, privacy and attribution readings, as the rule says;
  - Holm's correction across the comparators and the four health datasets, with its registry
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
- A signed tag.
- ADR [`research/e1-evaluation-protocol`](../docs/adr/research/e1-evaluation-protocol.md) revised
  in place.

**Out.**

- Any score, rehearsal or fit on a confirmatory dataset.
- Any change after the tag.

**Findings from planning.**

- Its comparator set is fixed after the three comparator units land, and holds the four matched
  controls `label-bootstrap`, `prior-shift`, `hb-marginals` and `eb-marginals` and every arm those
  units build.
  [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision carries
  `hb-marginals` and `eb-marginals` forward beside E12's two, a choice made after E19's data were
  read; the matched-control reading calls E19's secondaries descriptive.
- NVD and VCDB are not registered by it: [RESEARCH section 11](../docs/RESEARCH.md#data) reads
  them as exploratory non-health families, each outside the health family and apart from ACS
  PUMS.

## Acceptance

- The registered comparators include every arm the three comparator units build.
- A test constructs every confirmatory `NamedRun` (`bko.evaluate.named_run`) in
  `bko.evaluate.named_runs.RUNS`.
- `git tag -v <tag>` verifies the signed tag, and each Configuration names the tagged commit.
- `make check` passes.
