---
id: baselines-bayes-net-speed
title: Profile and speed up the Bayesian network baseline with the same rows
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Profile and speed up the Bayesian network baseline with the same rows

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bayes-net` (`src/bko/baselines/bayes_net.py`) learns a GreedyBayes structure by mutual
information (`learn`, `mutual_information`) and draws by copying a training value per state
(`draw`, `_copy_donors`). It is the costliest in-lock arm on a thin removal, and the confirmatory
comparisons run it.

**Findings from planning.** Read from log timestamps on 2026-12-16: on `e12-thin`, `bayes-net`
took the most time of any arm per holdout, part of it in attempts refused for a row-limit
shortfall (see [`evaluate-parallel-retries`](evaluate-parallel-retries.md)). Its code has not been
profiled.

## Scope

**In.**

- A profile of one fit and draw, recorded in the PR.
- Changes that keep every drawn row: computing each candidate parent set's counts once and reusing
  them across candidates, vectorizing the mutual information and the per-state donor copy, in the
  same order of float operations where a sum feeds a choice.

**Out.**

- Changing the structure search, `k`, the bins or the priors, which would change rows.

## Validation before a run

Required. A tie in mutual information decides an edge, so a reordered sum can change the learned
structure and every row after it. Before any run uses the change, compare the learned network and
the drawn rows with the current code's on every frame a registered run uses, at several seeds,
byte for byte, and rerun one recorded holdout's `score` and compare its sha256s; the PR states
both.

## Acceptance

- A test, with the current code frozen in `tests/` as the oracle, finds equal networks and rows on
  fixture frames with ties, constant fields and one-state fields, at several seeds.
- `make check` passes.
