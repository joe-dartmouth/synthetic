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

`bayes-net` (`src/bko/baselines/bayes_net.py`) is the costliest in-lock arm on a thin removal,
and the confirmatory comparisons run it. ADR
[`research/bayesian-network-baseline`](../docs/adr/research/bayesian-network-baseline.md)
already records byte-identical speedups: `learn` computes each mutual information once per field
and parent set and counts with `np.bincount`, and the draw is grouped against a scalar oracle.

**Findings from planning.** Read on 2026-12-16 from the log timestamps of the `e12-thin` slices
(`runs/e12-1` to `runs/e12-10`, `scores.log`): `bayes-net` took the most time of any arm per
holdout, part of it in its four row-limit retries (see
[`evaluate-parallel-retries`](evaluate-parallel-retries.md)). Its code has not been profiled.

## Scope

**In.**

- A profile of one fit and draw on an `e12-thin` holdout, recorded in the PR with its command;
  the profile decides the target, with the per-field donor copy (`_copy_donors`) and the
  1,000,000-row draw loop the first suspects.
- Changes that keep every drawn row: the same `rng` call order; mutual information still summed
  by Python's compensated `sum` over the same `Counter` order with `math.log`, never a numpy
  reduction or `np.log`; and `learn` still taking the first maximal candidate.
- The ADR's list of speedups edited in place and its `updated` bumped.

**Out.**

- Changing the structure search, `k`, the bins or the priors, which would change rows.

## Validation before a run

Required. A 1-ulp change in a mutual information can flip an edge and every row after it. Before
any run uses the change, compare the learned edge list and parent order and the drawn rows with
the current code's on every frame a registered run uses (E12's, E13's and the confirmatory
frames), at several seeds, on both the Mac and a Linux GB10 machine, and rerun `score` on one free
recorded `e12-thin` slice and compare its sha256s; the PR states both.

## Acceptance

- A test, with the current code frozen self-contained in `tests/` as the oracle, finds equal
  `float.hex` of every mutual information, equal networks and equal rows on fixture frames with
  exact ties from duplicated columns, near ties, constant and one-state fields, at several seeds.
- The ADR is revised and its `updated` bumped; `make check` passes, and the docs match.
