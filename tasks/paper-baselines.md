---
id: paper-baselines
title: Prepare modern synthesis and prediction comparators
status: blocked
depends_on: paper-control-results
blocks: paper-scarcity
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
The comparator set is split across this unit and three siblings: this unit holds TabSyn, ReTabSyn,
CuTS and TabPFN beside the built TabDDPM and CLLM arms,
[`paper-baselines-llm`](paper-baselines-llm.md) holds GReaT and REaLTabFormer,
[`paper-baselines-trees`](paper-baselines-trees.md) holds ARF and ForestDiffusion, and
[`paper-baselines-recent`](paper-baselines-recent.md) holds AugMask, Cai et al. and Hasny et al.

## Scope

Reuse TabDDPM. Pin TabSyn and ReTabSyn implementations and weights. Pin CuTS (Vero et al. 2024)
with declarative constraints restricted to K (ADR
[`research/matched-knowledge-controls`](../docs/adr/research/matched-knowledge-controls.md),
Decision 1) and run it on E6's Diabetes 130 frame at both removal fractions, whatever
`paper-control-results` reads: it is the closest published method that turns declarative knowledge
into synthetic records, and its full-removal fill shows whether constraint-guided fine-tuning on
observed support reaches a cell the data lacks. Record any part of K its specification language
cannot express. Add TabPFN trained or
conditioned on the same retained real examples without augmentation. Document limits, constraint
inputs, tuning budget, training time and compute. Keep test outcomes out of reward design,
constraint specification, model selection and preprocessing.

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
- It retires the TabSyn entry of [`docs/IDEAS.md`](../docs/IDEAS.md#diffusion-generators-tabsyn)
  or links it to this unit.

## Acceptance

A small common-split fixture exercises each comparator. Register named development runs and
specify separate prediction and correlation-fidelity readings, and document unsupported frames and
short fills.
