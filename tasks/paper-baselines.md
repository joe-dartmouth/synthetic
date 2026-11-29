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

## Scope

Reuse TabDDPM. Pin TabSyn and ReTabSyn implementations and weights. When `paper-control-results`
reads `above` on E19's primary contrast under
[RESEARCH section 11](../docs/RESEARCH.md#matched-control-reading) or on E13's `bko-nomap` recall
contrast under the [control reading rule](../docs/RESEARCH.md#control-reading-rule), also pin CuTS
(Vero et al. 2024) with declarative constraints restricted to K (ADR
[`research/matched-knowledge-controls`](../docs/adr/research/matched-knowledge-controls.md),
Decision 1), or record why its specification language cannot express a frame. Add TabPFN trained or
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

A small common-split fixture exercises each active comparator, or records the
`paper-control-results` branch that leaves CuTS inactive. Register named development runs and
specify separate prediction and correlation-fidelity readings, and document unsupported frames and
short fills.
