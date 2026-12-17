---
id: evaluate-share-one-undefined
title: Score a one-label fill-only training set as undefined
status: ready
depends_on: --
blocks: evaluate-share-one-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/synthetic-share-ablation
---

# Score a one-label fill-only training set as undefined

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[E18](../docs/EVIDENCE.md#e18-synthetic-share-sweep-on-the-diabetes-130-frame)'s share 1
(`e18-all`, slices `e18-alla` to `e18-allj`) has no reading. At share 1 every real training row
is dropped, so each arm's classifier trains on its fill alone, and `tvae`'s fill held one label.
ADR [`research/synthetic-share-ablation`](../docs/adr/research/synthetic-share-ablation.md)
Decision 6 stops the run on such a fill, so every slice stopped within its first two holdouts
with no `scores.csv` row written:

```
ERROR bko.evaluate: holdout 1 arm tvae trains on 50052 rows of 1 labels; a classifier needs both
```

One arm's undefined fit stops the other seven arms' readings, `bko-direct`'s among them. A plain
rerun stops the same way, since the fills are seeded. The repository already scores a replica of
fewer than two labels as undefined and carries on (`_replica_scores` in
`src/bko/evaluate/run_scores.py`); this unit gives the training set the same rule, so
[`evaluate-share-one-results`](evaluate-share-one-results.md) can run share 1.

## Scope

**In.**

- The fix, in `_arm_scores` of `src/bko/evaluate/run_scores.py`: where the training set holds
  rows of fewer than `MIN_LABELS` labels, write NaN for every `Source.AUGMENTED` measure under
  the keys a fit writes (each model of `models` in its order, with the calibration measures when
  `calibration` holds and `auc-roc` when `roc` holds), in place of raising `EvaluationError`.
  `undefined()` in `src/bko/evaluate/utility.py` writes recall, precision and `auc-pr` only, so
  it gains the calibration and `auc-roc` keys under the same flags as `utility`, or the fix
  derives the keys from `utility`'s, so a blank holdout and a fitted one hold the same keys.
  The arm's `Source.ADDED` rows (`rows`, `test-copies`, the distances, `code-share-error`) are
  still written as now.
- A WARNING per such fit, `undefined training holdout=%d arm=%s rows=%d labels=%d held=%s`, in
  the replica line's form, and after the last holdout an
  `undefined trainings arm=%s holdouts=%d of=%d` WARNING per arm with such a fit, so the operator
  sees the count.
- Every path that reaches `_arm_scores` takes the rule: `score` (`bko.evaluate.run`), and
  `rows` and `panel` through `rescore` in `src/bko/evaluate/shared.py`. `prior-shift` solves
  offsets on out-of-fold fits of the training set; that arm is refused at a synthetic share
  (`tests/test_evaluate_share.py`), so the fix asserts it is not reached rather than handling it.
- ADR Decision 6 amended: a fill that leaves the training set of one label scores that arm's
  classifier measures as undefined at that holdout, with the WARNING, and the run goes on; an
  empty training set still stops the run. The ADR's Gained line (share 1 stops) and its Pinned
  by list follow, and `updated:` moves.
- The `score` log paragraph of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md), beside the
  replica's `undefined` line, for the two new lines; the `_arm_scores` docstring's Raises.
- `tests/test_evaluate_share.py`:
  `test_a_share_1_fill_of_fewer_than_two_labels_names_its_holdout_and_arm` becomes a test that
  the run completes, the one-label arm's classifier measures are NaN at that holdout under the
  same keys as a fitted holdout, its `Source.ADDED` rows are present, the other arms are
  unchanged, and the two WARNINGs are logged; an empty training set still raises.

**Out.**

- Running share 1, and E18's record: [`evaluate-share-one-results`](evaluate-share-one-results.md).
- `e18-all`'s `RUNS` entry, its arms and its slices, which stay as registered.
- Any run that completed: its training sets held both labels, so its bytes are unchanged.

## Acceptance

- The tests above, and a test through `rows` or `panel`'s `rescore` that a one-label training
  set scores blank there too, each failing before the fix.
- `means` and `paired` read a scores file with a blank arm at one holdout, counting it blank
  (a test over such a file, or a cited existing one).
- A fixture run whose training sets all hold both labels writes byte-equal scores and log lines,
  timing fields aside, before and after the fix, so no completed run moves.
- `make check` passes, and the docs match.
