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

The random forest and extra trees take most of a `panel` arm's model time (ADR
[`research/classifier-panel`](../docs/adr/research/classifier-panel.md), Consequences), and the
ADR fixes both at `n_jobs=1` (`build_rf` and `build_et` in `src/bko/evaluate/classifier.py`).
scikit-learn draws each tree's seed from `random_state` before it builds any tree, so the fitted
trees do not depend on `n_jobs`; its `predict_proba` adds the trees' probabilities in thread
completion order, so prediction stays on one thread.

**Findings from planning.** On 2026-12-16 at commit `0e3bace`, at 83k training rows, the forest
fit in 11.3 s on four threads against 42.5 s on one, and extra trees in 15.2 s against 57.7 s,
together most of a panel arm's model time; fitted at 1 and at 4 threads and predicted at
`n_jobs=1`, each gave byte-equal `predict_proba`.

## Scope

**In.**

- `probabilities` fitting `Model.RF` and `Model.ET` at a thread count and setting `n_jobs=1` on
  the fitted step before predicting. joblib's threads fall outside `threadpool_limits`, which is
  why the count reaches the fit and why the bytes hold. The count is one setting, default 1 under
  the gate, set for the `panel` reading and logged with its `versions` line.
- `tests/test_evaluate_classifier.py`'s pinned settings updated to match.
- The ADR's Decision Driver, its settings, its Threads bullet and paragraph and its Consequences
  edited in place, its Rationale saying why the bytes hold, a dated `## Ruled Out` row for
  `n_jobs=1` and its `updated` bumped.
- The `panel` entries of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) and `AGENTS.md`
  Commands, for the setting.

**Out.**

- The regression, the boosting model and the multilayer perceptron, whose sums the thread pin
  guards.

## Validation before a run

Required before a big run reads with it: rerun one holdout of a recorded run's `panel` reading at
the branch and compare its CSV rows by sha256 with the recorded ones, on each machine type that will run it. The PR states which.

## Acceptance

- A test fits each forest, bootstrapped and not, on a fixture with class imbalance and missing
  values, at one thread and repeatedly at 2 and at more than the cores, predicts each at `n_jobs=1` and finds the
  probabilities byte-equal.
- A golden fixture under `tests/`, the `panel` CSV rows the current code writes for a small frame,
  equals the new code's rows byte for byte.
- The ADR is revised and its `updated` bumped; `make check` passes, and the docs match.
