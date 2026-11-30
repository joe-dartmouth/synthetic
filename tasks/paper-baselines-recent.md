---
id: paper-baselines-recent
title: Run the recent published methods as baselines where they apply
status: blocked
depends_on: paper-control-results
blocks: paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Run the recent published methods as baselines where they apply

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The paper compares BKO against old and new methods, and the comparator set is split across
[`paper-baselines`](paper-baselines.md) and its siblings. AugMask (Kim 2026), Cai et al. on
temporal shift (2025) and Hasny et al. on missing values (2026) are the recent works nearest the
paper's claim. [`paper-novelty`](paper-novelty.md) compares them in prose; this unit runs each as
an arm where its method can.

## Scope

Register AugMask, Cai et al. and Hasny et al. in [`docs/literature.md`](../docs/literature.md)
from their primary sources first. Then run each as a comparison arm on a development frame where
its method produces records or predictions there, with the same retained real rows as the
comparators of [`paper-baselines`](paper-baselines.md). Where a method does not apply, record the
reason instead of an arm: a method that addresses missing values, not missing cells, is recorded as
such. Record training time, compute, tuning budget, unsupported frames and short fills. Keep test
outcomes out of model selection and preprocessing.

**Findings from planning.**

- The identifiers of all three works are unread; the registration is a finding of
  [`paper-novelty`](paper-novelty.md#scope), which names the works and the primary-source check.
  Whichever of the two units lands first registers them, and the other reads the entries in place.
- A comparator that cannot join the lock follows the benchmark environments of
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments) and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md).
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).

## Acceptance

Each work is registered and checked against its primary source. A small common-split fixture
exercises each arm that runs. Register named development runs and specify separate prediction and
correlation-fidelity readings. Each work that does not run has its reason recorded beside its
frame, with the unsupported frames and short fills of the ones that do.
