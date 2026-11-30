---
id: paper-baselines-llm
title: Run fine-tuned language-model generators as baselines
status: blocked
depends_on: paper-control-results
blocks: paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Run fine-tuned language-model generators as baselines

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The paper compares BKO against old and new methods, and the comparator set is split across
[`paper-baselines`](paper-baselines.md) and its siblings. GReaT (Borisov et al. 2023) and
REaLTabFormer (Solatorio and Dupriez 2023) fine-tune a language model on the table: the nearest
learned counterparts of the CLLM arms, which prompt a model without fine-tuning it.
[`docs/IDEAS.md`](../docs/IDEAS.md#cllm-and-great-as-alternative-generators) ruled both out for
their training cost. The request to make every modern technique a baseline reverses that: a
comparison that omits the fine-tuned language-model family leaves the paper's claim against new
methods open, and the cost is recorded, not avoided.

## Scope

Run GReaT (`borisov-2023`) and REaLTabFormer (`solatorio-2023`) as comparison arms on the same
development frames as the comparators of [`paper-baselines`](paper-baselines.md), each fine-tuned
only on the retained real rows of its cell removal. Pin implementations, base models and weights.
Record training time and compute per fit, beside the figure GReaT's paper reports. Document the
tuning budget, unsupported frames and short fills. Keep test outcomes out of model selection and
preprocessing.

**Findings from planning.**

- A comparator that cannot join the lock follows the benchmark environments of
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments) and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md).
- Both works are registered in [`docs/literature.md`](../docs/literature.md) as `borisov-2023` and
  `solatorio-2023`; this unit checks each against its primary source.
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).
- It updates the IDEAS entry
  [CLLM and GReaT as alternative generators](../docs/IDEAS.md#cllm-and-great-as-alternative-generators)
  to link this unit in place of ruling the two out.

## Acceptance

A small common-split fixture exercises each comparator. Register named development runs, record
training time and compute, and specify separate prediction and correlation-fidelity readings.
Document unsupported frames and short fills.
