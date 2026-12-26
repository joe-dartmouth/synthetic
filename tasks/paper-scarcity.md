---
id: paper-scarcity
title: Register a paired support-removal and knowledge-quality sweep
status: blocked
depends_on: evaluate-confirmatory-registration
blocks: paper-scarcity-results
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/automatic-mapping, research/language-model-comparators, research/modern-comparators, research/tree-ensemble-comparators
---

# Register a paired support-removal and knowledge-quality sweep

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

E5 varies training size, E18 varies synthetic share and P3 supplies removal fractions. The paper
needs performance indexed by surviving target-cell observations.

## Scope

Reuse matching P3 masks and existing splits. Nest removals within several prespecified cells per
dataset from full support through zero. Keep the test split fixed and train every method only on
retained rows. For `bko-draw` and each core ablation that reads it, perturb the field-to-concept
mapping used to select donors. At each severity, use the same seeded subset of mappings for
plausible incorrect assignments and for deletion. Require a fixture where the perturbation changes
the eligible donor pool and the generated records with the seed fixed. Treat a closure-only edge
deletion as a trace control. Test probability or relation corruption only on a named variant whose
draw consumes that input. Include zero external information and measure the amount retained.

The arms, by the removal levels they run at:

- every level: `bko-draw`, the six core ablations of [`draw-ablations`](draw-ablations.md), the
  matched controls, oversampling, no augmentation, the full-data reference, `arf` and the
  classifier `tabpfn`. An ablation that cannot plan on a frame is left out there, with its reason;
- every level, in runs of their own: the appendix variants `draw-ablations` lists, descriptive. One
  that refuses at a level is recorded so, and stops no other arm;
- two levels alone, zero support and one scarce level: the slow generators `forest-diffusion`,
  `tabsyn`, `cuts`, `great` and `realtabformer`. The scarce level is the thin fraction the
  confirmatory registration fixes for the cell, or a development run's own.

A generator is not fitted again where a recorded run has an equal experiment: full removal on the
registered cells, and the levels the comparators' development runs hold.

**Findings from planning.**

- Decided by the user: `bko-draw` and all the ablations run on the sweep, and the slow generators at
  two levels, since each level needs new fits of each.
- `bko-capped` refused a thinned cell in
  [E14](../docs/EVIDENCE.md#e14-donor-floor-and-reuse-cap-on-the-diabetes-130-removal) and E20,
  which is why the appendix variants run apart.
- An ablation reads what its part of the method adds at each level of support, so the figure can
  say where the hierarchy, the mapping, the data prior and the donors each help.
- The mapping perturbation reuses the hand rows' permutation
  `bko.ontology.automatic.permuted` (ADR `research/automatic-mapping`, Decision 8).
- "P3 masks" means P3's registered removals (`bko.evaluate.runs_published.P3`), not its results.
- The sweep's mapping perturbation draws through the same widening as E22's `above` contrast;
  the widening split of ADR
  [`research/automatic-mapping`](../docs/adr/research/automatic-mapping.md), Decision 10, is the
  reading that separates the two, and
  [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) records it.

## Acceptance

Register the full-data reference, no augmentation, oversampling, matched controls, `bko-draw`, the
core ablations, the appendix variants in their own runs, and, at the levels Scope gives each, the
arms `great` and `realtabformer` (ADR
[`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)), the
arms `tabsyn` and `cuts` and the classifier `tabpfn` (ADR
[`research/modern-comparators`](../docs/adr/research/modern-comparators.md)), the tree-ensemble arms
`arf` and `forest-diffusion` (ADR
[`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)). A test
holds each entry's arms and removal level to literals. Fix subgroup and overall recall, AUC-PR,
false-positive rate at a training-selected cutoff, calibration metric, denominators and paired
intervals. Set undefined metric and multiplicity rules. Target four to six real datasets including
nonmedical ACS. Register distinct sweep entries after the confirmatory registration releases the
protected frames. Keep ACS exploratory.
