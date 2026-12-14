---
id: paper-baselines
title: Prepare modern synthesis and prediction comparators
status: ready
depends_on: --
blocks: evaluate-confirmatory-registration, paper-baselines-results, paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Prepare modern synthesis and prediction comparators

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

Predictive utility can survive imperfect joint fidelity. Constraint-guided synthesis and strong
predictors on scarce real data can also close or bound the observed gap.

The paper compares BKO against old and new methods, so every modern technique is a run baseline.
The comparator set is split across this unit, its sibling and two built arms: this unit holds
TabSyn, ReTabSyn, CuTS and TabPFN beside the built TabDDPM and CLLM arms,
[`paper-baselines-llm`](paper-baselines-llm.md) holds GReaT and REaLTabFormer, and the arms `arf`
and `forest-diffusion` hold ARF and ForestDiffusion (ADR
[`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)).
AugMask, Cai and Ye and Hasny et al. run as no arm (ADR
[`research/recent-method-applicability`](../docs/adr/research/recent-method-applicability.md)).

## Scope

Every fit follows the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on).

Reuse TabDDPM. Pin TabSyn and ReTabSyn implementations and weights. Run TabSyn, ReTabSyn and
TabPFN on E6's Diabetes 130 frame at both removal fractions and on E3's Synthea frame at 0.9, the
frames of the control runs. Pin CuTS (Vero et al. 2024) with declarative constraints restricted to
K (ADR [`research/matched-knowledge-controls`](../docs/adr/research/matched-knowledge-controls.md),
Decision 1) and run it on E6's Diabetes 130 frame at both removal fractions: CuTS fine-tunes a
generator under declarative constraints, and its full-removal fill shows whether constraint-guided
fine-tuning on observed support reaches a cell the data lacks. Record any part of K its
specification language cannot express, and, where it cannot express a whole frame, record why.
Add TabPFN trained or conditioned on the same retained real examples without augmentation.
Document limits, constraint inputs, tuning budget, training time and compute. Keep test outcomes
out of reward design, constraint specification, model selection and preprocessing.

**Findings from planning.**

- A comparator that cannot join the lock, as TabSyn, ReTabSyn and CuTS may not, follows the
  benchmark environments of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments)
  and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md).
- This unit runs before `paper-novelty`, so its ADR and `docs/EVIDENCE.md` Configuration register
  ReTabSyn (Lin 2026), TabPFN and CuTS (Vero et al. 2024,
  [PMLR v235 vero24a](https://proceedings.mlr.press/v235/vero24a.html)) in
  [`docs/literature.md`](../docs/literature.md) from their primary sources (`TabDDPM` is
  `kotelnikov-2023` and `TabSyn` is `zhang-2024`).
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).

## Acceptance

Each fit records the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on), training time and compute included.
`python -m bko.baselines <method>` gains the keys `tabsyn`, `retabsyn` and `cuts`, or the bench
runner of a comparator outside the lock does, and `tests/test_baselines_methods.py` covers each;
TabPFN joins as `tabpfn` in the classifier reading that scores it (`bko.evaluate.classifier`),
covered by `tests/test_evaluate_panel.py`. A small common-split fixture exercises each comparator.
Register named development runs and specify separate prediction and correlation-fidelity readings,
and document unsupported frames and short fills.
