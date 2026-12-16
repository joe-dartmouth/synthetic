---
id: evaluate-panel-forest-jobs
title: Fit the panel's forests on several threads
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Fit the panel's forests on several threads

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The random forest and extra trees take most of a `panel` arm's model time, and ADR
[`research/classifier-panel`](../docs/adr/research/classifier-panel.md) fixes both at
`n_jobs=1` (`build_rf` and `build_et` in `src/bko/evaluate/classifier.py`). scikit-learn draws
each tree's seed from `random_state` before it builds any tree, so the fitted trees do not depend
on `n_jobs`.

## Scope

**In.**

- `build_rf` and `build_et` fitting with a measured thread count and predicting with
  `n_jobs=1`, with the ADR's settings edited in place and its Rationale saying why the bytes hold.

**Out.**

- The regression, the boosting model and the multilayer perceptron, whose sums the thread pin
  guards.

## Acceptance

- A test fits each forest at one and at several threads on a fixture and finds the predicted
  probabilities byte-equal.
- One holdout of a recorded run's `panel` reading, rerun at the branch, equals its recorded CSV
  rows byte for byte; the PR states which.
- `make check` passes.
