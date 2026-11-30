---
id: paper-baselines-recent
title: Run the recent published methods as baselines where they apply
status: blocked
depends_on: paper-control-results
blocks: evaluate-confirmatory-registration, paper-novelty, paper-scarcity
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

Every fit follows the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on).

First, register AugMask, Cai et al. and Hasny et al. in
[`docs/literature.md`](../docs/literature.md) from their primary sources. Then test each for
applicability: a method applies when it produces records or predictions for a removed cell of a
development frame of
[`paper-baselines`](paper-baselines.md), E6's Diabetes 130 frame at both removal fractions or E3's
Synthea frame at 0.9. Run each method that applies as a comparison arm on each frame where it
applies, with the same retained real rows as the comparators of `paper-baselines`. Pin each
implementation's version or commit. Where a method does not apply, record the reason instead of an
arm: a method that addresses missing values, not missing cells, is recorded as such. Record
training time, compute, tuning budget, unsupported frames and short fills. Keep test outcomes out
of model selection and preprocessing.

**Findings from planning.**

- The identifiers of all three works are unread. This unit registers them, with the
  primary-source check [`paper-novelty`](paper-novelty.md#scope) names, and `paper-novelty`, which
  waits for it, reads the entries in place.
- A comparator that cannot join the lock follows the benchmark environments of
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments) and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md).
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).

## Acceptance

Each work is registered and checked against its primary source, and each has its applicability
test recorded beside each frame. Each fit records the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on), pinned version, training time and
compute included. `python -m bko.baselines <method>` gains a key for each method that runs, among
`augmask`, `cai` and `hasny`, or the bench runner of a comparator outside the lock does, and
`tests/test_baselines_methods.py` covers each. A small common-split fixture exercises each arm that
runs. Register named development runs and specify separate prediction and correlation-fidelity
readings. Each work that does not run has its reason recorded beside its frame, with the
unsupported frames and short fills of the ones that do.
