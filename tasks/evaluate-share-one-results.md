---
id: evaluate-share-one-results
title: Run and record E18's share 1
status: blocked
depends_on: evaluate-share-one-undefined
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/synthetic-share-ablation
---

# Run and record E18's share 1

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[E18](../docs/EVIDENCE.md#e18-synthetic-share-sweep-on-the-diabetes-130-frame) reads shares 1/50
to 1/2 and records share 1 as stopped under ADR
[`research/synthetic-share-ablation`](../docs/adr/research/synthetic-share-ablation.md)
Decision 6. Share 1 is the sweep's end point, every training row synthetic, so its reading says
whether `bko-direct` stays non-inferior to `real` with no real row beside it. Once
[`evaluate-share-one-undefined`](evaluate-share-one-undefined.md) lands, a one-label fill blanks
its arm at that holdout and the run goes on.

Nothing of the stopped runs is reused. Their folders hold an empty `scores.csv` each, and only
`e18-alla`'s holds a `fills.jsonl`, for one holdout of 100; `score` writes its CSV when a slice
ends and keeps fills for completed holdouts only, and the slices run in parallel, so skipping
that holdout saves no wall time. The stopped folders stay as E18's record of the stop.

## Scope

**In.**

- The pipeline E18's other shares ran, at one commit with the fix and every landed runtime unit
  of [`direct-index.md`](direct-index.md), on this project's Mac, into fresh folder ids after the
  last one E18 records:
  - `score` for each of the ten slices `e18-alla` to `e18-allj`, all ten at once, started the way
    E18's were, kept awake and refused on battery power;
  - `rows`, then `panel`, per slice;
  - `merge` of the ten scores into `e18-all`, and of the ten panel scores;
  - `privacy` over the ten `rows` stores.
- The readings E18's other shares have: `paired` `bko-direct:real` on flagged recall under the
  regression and the boosting model, and `means`, from the panel merge as E18 reads it, since the
  score merge carries no `brier`.
- Per arm, the count of holdouts its training set left undefined, from the
  `undefined trainings` WARNINGs, reported beside the reading. If `bko-direct` or `real` is blank
  at a holdout, the PR says how many holdouts the pair reads.
- [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) E18: the share-1 rows in Runs (each folder's files
  with sha256, as the other shares'), share 1 in Result and Read against, and the stopped
  folders kept as the record of the first attempt. The ADR's Gained line names share 1 as read.

**Out.**

- Rerunning shares 1/50 to 1/2, whose readings stand.
- Any change to `e18-all`'s `RUNS` entry or arms.

## Before the run

- The fix and the runtime units have landed, and `make check` passes on `main` at the commit
  that runs.
- Watch the first holdouts: each slice's first `tvae` holdout should log `undefined training`
  and the slice go on to its next holdout. A slice that logs an `ERROR` stops the run for
  diagnosis before the other stages start.
- Measured on E18 (shares 1/2 and 1, sharing the Mac with other slices): a share-1 holdout took
  1.5 to 1.75 h of `score`, a share-1/2 slice took 11 to 12.5 h, its `rows` and `panel` about
  2 h and 3.5 h, and share 1/2's `privacy` about 44 h. Share 1 asks each arm for twice share
  1/2's rows, so before the runtime units it would take roughly 15 to 18 h of `score`, 3 h and
  5 h of `rows` and `panel`, and 1.5 to 2 days of `privacy`. The PR records the actual times.

## Acceptance

- All ten slices' `score`, `rows` and `panel` exit 0; one `versions` line across them, at a
  clean commit; both merges and `privacy` exit 0.
- E18's share-1 Runs, Result and Read against recorded, every figure from a file cited by
  sha256, and the blank counts per arm stated.
- `make check` passes, and the docs match.
