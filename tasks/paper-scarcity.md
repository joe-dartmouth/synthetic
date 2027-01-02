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
dataset from full support through zero, every level at the same holdout seeds. Keep the test split
fixed, and train every method only on retained rows.

**The arms, by the removal levels they run at.**

- Every level: `bko-draw`, the matched controls (the four the confirmatory registration holds, with
  `bko-pool-random` and the permuted mapping on development frames alone), oversampling, no
  augmentation, the full-data reference, `arf` and the classifier `tabpfn`.
- Every level, in runs of their own beside `none`, `real` and `bko-draw`: the core ablations of
  [RESEARCH section 11](../docs/RESEARCH.md#ablations-and-comparators), so an ablation's refusal
  cannot stop `bko-draw`. `bko-draw-noexclusive` is left out on a frame with no exclusive field,
  where its fill is `bko-draw`'s, and runs on the others, which ADR
  [`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Decision 15,
  names.
- Every level, in further runs, descriptive: the appendix variants the same section lists. A refusal
  ends that run alone.
- Two levels alone, zero support and one scarce level, on one cell per dataset: the slow generators
  `forest-diffusion`, `tabsyn`, `cuts`, `great` and `realtabformer`. The cell and the scarce level
  are those of the confirmatory registration, its thin fraction, or on a development frame those of
  the comparators' runs.

An arm that cannot run on a frame, such as those
[`confirmatory-arm-limits`](confirmatory-arm-limits.md) names, is left out there with its reason. An
arm that refuses a level is recorded as refused at it. The paid `bko` is not on the sweep.

**Reuse.** A slow generator is not fitted again where a recorded run holds its fits at an equal
experiment: full removal on the registered cells, and both levels on the development frames. The
unit registers, per slow generator, dataset and level, either a new fit or the source run with its
commit and the sha256 of its scores. Reuse needs an equal experiment outside the arms, frame digest,
split and settings, and the reused scores join through `paired --against-run`.

**The mapping perturbation.** For `bko-draw` and each core ablation that reads it, perturb the
field-to-concept mapping, for its donors and its `is_a` pairs alike. At each severity, use the same
seeded subset of mappings for plausible incorrect assignments and for deletion. Require a fixture
per arm where the perturbation changes the generated records with the seed fixed. Treat the deletion
of an `is_a` edge that is not a kept pair of `bko-draw` as a trace control: a dropped or an implied
edge changes no record. On ACS all 247 pairs are dropped (ADR
[`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Rationale), so
every edge deletion there is a trace control, and the edge deletions read nothing about knowledge
quality on ACS. Test probability corruption only on a named variant whose draw consumes that input.
Include zero external information and measure the amount retained.

**Findings from planning.**

- Decided by the user: `bko-draw` and all the ablations run on the sweep, and the slow generators
  run at two levels.
- Each level needs new fits of each generator, which is what makes the slow ones costly here. `arf`
  and `tabpfn` fit quickly, so they run at every level.
- `bko-capped` refused a thinned cell in
  [E14](../docs/EVIDENCE.md#e14-donor-floor-and-reuse-cap-on-the-diabetes-130-removal) and
  [E20](../docs/EVIDENCE.md#e20-microaggregated-count-fields-on-the-diabetes-130-removal), which is
  why the ablations run apart.
- `bko-draw-nohier`, `bko-draw-nocoherent` and `bko-draw-nofloor` each read one part of the method
  at each level of support, and so does `bko-draw-noexclusive` on a frame with an exclusive field;
  at zero support, in a run that flags the emptied cell alone, `bko-draw-nofloor` draws `bko-draw`'s
  bytes. `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-kb` each lose more than the part they
  name, so the contrast of each reads together all the parts that ADR
  [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md), Core ablations,
  gives it.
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
core ablations, `bko-draw-noexclusive` among them only on a frame with an exclusive field, the
appendix variants in their own runs, and, at the levels Scope gives each, the arms `great` and
`realtabformer` (ADR
[`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)), the
arms `tabsyn` and `cuts` and the classifier `tabpfn` (ADR
[`research/modern-comparators`](../docs/adr/research/modern-comparators.md)), the tree-ensemble arms
`arf` and `forest-diffusion` (ADR
[`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)). A test
holds the full list of entries by name, and each one's dataset, cell, removal level, arms, holdout
seeds, quota rule, cutoff and `decontaminate=False` to literals. A test holds each reused run's
experiment equal to its level's outside the arms. Per arm that reads the mapping, a fixture shows
its records change under the perturbation, and `bko-draw-nomap`'s stay byte-equal. The
`docs/EVIDENCE.md` Configurations are written at `not yet run`, and `make check` passes. Fix
subgroup and overall recall, AUC-PR, false-positive rate at a training-selected cutoff, calibration
metric, denominators and paired intervals. Set undefined metric and multiplicity rules. Target four
to six real datasets including nonmedical ACS. Register distinct sweep entries after the
confirmatory registration releases the protected frames. Keep ACS exploratory.
