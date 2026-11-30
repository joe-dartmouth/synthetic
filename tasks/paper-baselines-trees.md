---
id: paper-baselines-trees
title: Run tree-ensemble generators as baselines
status: blocked
depends_on: paper-control-results
blocks: evaluate-confirmatory-registration, paper-scarcity
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Run tree-ensemble generators as baselines

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The paper compares BKO against old and new methods, and the comparator set is split across
[`paper-baselines`](paper-baselines.md) and its siblings. ARF (Watson et al. 2023) and
ForestDiffusion (Jolicoeur-Martineau et al. 2023) are the modern tree-ensemble generators. B1
runs only sequential CART beside `bko`
([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#b1-classical-baselines)).

## Scope

Every fit follows the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on).

Run ARF (`watson-2023`) and ForestDiffusion (`jolicoeur-martineau-2023`) as comparison arms on the
development frames of [`paper-baselines`](paper-baselines.md): E6's Diabetes 130 frame at both
removal fractions and E3's Synthea frame at 0.9, each fit only on the retained real rows of its
cell removal. Pin versions. Record training time and compute. Document the tuning budget,
unsupported frames and short fills. Keep test outcomes out of model selection and preprocessing.

**Findings from planning.**

- Whether the two join the lock or a benchmark environment is this unit's first decision.
  [`docs/IDEAS.md`](../docs/IDEAS.md#tree-based-generators-arf-and-forestdiffusion) says each
  resolves on Python 3.14 under a scratch copy of the lock (checked 2026-10-28) and neither has been
  installed or run. A comparator that stays outside follows the benchmark environments of
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#benchmark-environments) and needs an ADR, under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md);
  one that joins the lock follows ADR `tooling/uv-ruff-ty` on the new extra.
- Both works are registered in [`docs/literature.md`](../docs/literature.md) as `watson-2023` and
  `jolicoeur-martineau-2023`; this unit checks each against its primary source.
- Its `RUNS` entries go before `p1-id` ([`direct-index.md`](direct-index.md#order-of-work)).

## Acceptance

Each fit records the comparator provenance of
[`direct-index.md`](direct-index.md#what-every-unit-relies-on), training time and compute included.
`python -m bko.baselines <method>` gains the keys `arf` and `forest-diffusion`, or the bench runner
of a comparator outside the lock does, and `tests/test_baselines_methods.py` covers each. A small
common-split fixture exercises each comparator. Register named development runs and specify
separate prediction and correlation-fidelity readings. Document unsupported frames and short
fills.
