---
id: paper-baselines-llm
title: Run fine-tuned language-model generators as baselines
status: ready
depends_on: --
blocks: evaluate-confirmatory-registration, paper-baselines-results, paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Run fine-tuned language-model generators as baselines

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The paper compares BKO against old and new methods, and the comparator set is split across this
unit and the arms ADR [`research/modern-comparators`](../docs/adr/research/modern-comparators.md)
and ADR [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md)
hold. GReaT (Borisov et al. 2023) and
REaLTabFormer (Solatorio and Dupriez 2023) fine-tune a language model on the table: the nearest
learned counterparts of the CLLM arms, which prompt a model without fine-tuning it.
Both run as arms because a comparison that omits the fine-tuned language-model family is
incomplete; their training cost is measured rather than avoided.

## Scope

Every fit follows the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on).

Run GReaT (`borisov-2023`) and REaLTabFormer (`solatorio-2023`) as comparison arms on the
development frames of TabSyn (ADR
[`research/modern-comparators`](../docs/adr/research/modern-comparators.md)): E6's Diabetes 130
frame at both removal fractions and E3's Synthea frame at 0.9, each fine-tuned only on the retained
real rows of its cell removal. Pin implementations, base models and weights. Record training time
and compute per fit, beside any training-time figure the primary source reports. Document the tuning
budget, unsupported frames and short fills. Keep test outcomes out of model selection and
preprocessing.

**Findings from planning.**

- A comparator that cannot join the lock follows the benchmark environments of
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments) and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md).
- Both works are registered in [`docs/literature.md`](../docs/literature.md) as `borisov-2023` and
  `solatorio-2023`; this unit checks each against its primary source.
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).

## Acceptance

Each fit records the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on), training time and compute included.
`python -m bko.baselines <method>` gains the keys `great` and `realtabformer`, or the bench runner
of a comparator outside the lock does, and `tests/test_baselines_methods.py` covers each. A small
common-split fixture exercises each comparator. Register named development runs and specify
separate prediction and correlation-fidelity readings. Document unsupported frames and short
fills.
