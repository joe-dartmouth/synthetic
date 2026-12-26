---
id: paper-scarcity-results
title: Measure scarcity curves and knowledge failure regimes
status: blocked
depends_on: paper-scarcity, evaluate-confirmatory-results, paper-baselines-results, paper-baselines-llm-rest
blocks: paper-manuscript, paper-freeze-rerun
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/removed-truth-reading
---

# Measure scarcity curves and knowledge failure regimes

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

A cross-dataset curve can show where outside knowledge helps and where its errors outweigh its benefit.

## Scope

Score the named development baseline runs on prediction and correlation fidelity. Run the
registered scarcity matrix after the tagged confirmatory results have been recorded. Preserve split
and mask identities, per-cell counts, compute, skipped comparisons and uncertainty. Compare
reconstruction against removed records only after fitting. Separate knowledge uncertainty from
variation across splits.

**Findings from planning.**

- Reconstruction against removed records uses `python -m bko.evaluate truth` over each run's `rows`
  stores (ADR [`research/removed-truth-reading`](../docs/adr/research/removed-truth-reading.md);
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation)), rather than a new distance measure.

## Acceptance

Produce a reproducible figure of performance versus remaining cell count with paired intervals and a
full-data reference, `bko-draw` beside its core ablations, and the slow generators as points at
their two levels. Name each arm and level left out or refused, with its reason. A reading against a
reused run whose `excluded` is not 0 is recorded as failed. Cite the command that draws the figure
from the run folders. Show dataset and subgroup variation, calibration and false-positive costs.
Report crossover regions or the absence of one and compare corruption and deletion at matched
severity.
