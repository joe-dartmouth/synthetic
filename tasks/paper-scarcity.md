---
id: paper-scarcity
title: Register a paired support-removal and knowledge-quality sweep
status: blocked
depends_on: evaluate-confirmatory-registration
blocks: paper-scarcity-results
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Register a paired support-removal and knowledge-quality sweep

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

E5 varies training size, E18 varies synthetic share and P3 supplies removal fractions. The paper
needs performance indexed by surviving target-cell observations.

## Scope

Reuse matching P3 masks and existing splits. Nest removals within several prespecified cells per
dataset from full support through zero. Keep the test split fixed and train every method only on
retained rows. For BKO-direct, perturb the field-to-concept mapping used to select donors. At each
severity, use the same seeded subset of mappings for plausible incorrect assignments and for
deletion. Require a fixture where the perturbation changes the eligible donor pool and the generated
records with the seed fixed. Treat a closure-only edge deletion as a trace control. Test probability
or relation corruption only on a named variant whose draw consumes that input. Include zero external
information and measure the amount retained.

**Findings from planning.**

- The mapping perturbation reuses the hand rows' permutation
  `bko.ontology.automatic.permuted` (ADR `research/automatic-mapping`, Decision 8).
- "P3 masks" means P3's registered removals (`bko.evaluate.runs_published.P3`), not its results.
- The sweep's mapping perturbation draws through the same widening as E22's `above` contrast;
  the widening split of ADR
  [`research/automatic-mapping`](../docs/adr/research/automatic-mapping.md), Decision 10, is the
  reading that separates the two, and
  [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) records it.

## Acceptance

Register the full-data reference, no augmentation, oversampling, matched controls, the arms
`great` and `realtabformer` (ADR
[`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)), the
arms `tabsyn` and `cuts` and the classifier `tabpfn` (ADR
[`research/modern-comparators`](../docs/adr/research/modern-comparators.md)),
the tree-ensemble arms `arf` and `forest-diffusion` (ADR
[`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)), and
BKO. Fix subgroup and overall
recall, AUC-PR, false-positive rate at a training-selected cutoff, calibration metric,
denominators and paired intervals. Set undefined metric and multiplicity rules. Target four to six real datasets including nonmedical ACS. Register
distinct sweep entries after the signed confirmatory registration releases the protected frames.
Keep ACS exploratory.
