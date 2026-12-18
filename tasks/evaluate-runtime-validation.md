---
id: evaluate-runtime-validation
title: Check each landed runtime unit against recorded bytes before a big run reads with it
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Check each landed runtime unit against recorded bytes before a big run reads with it

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

A runtime unit lands on gate tests and short pilots. A gate test proves a unit's bytes on
fixtures, and a pilot proves them on one small slice. A run that reads with a setting above 1, or
with reused rows, needs the same bytes on a whole recorded holdout, and those checks take hours or
the second machine, so no unit's PR holds them.

## Scope

A baseline rule governs every item. A recorded sha256 is a baseline only when
`git diff <run commit> HEAD -- src/bko` shows no change to the reading. Otherwise run the
pre-change commit and `main` into fresh folders and compare those. Never compare a Mac sha256 with
a GB10 one.

**This project's Mac.**

- Pattern cache: run `trace` on one recorded `bko-direct` holdout and compare the `arm` line's
  sha256 with the recorded one, for `tableshift-id` (`runs/p1-1`, `p1-id`) and `tableshift-ood`
  (`runs/p1-2`, `p1-ood`) once the TableShift archive is under `data/`, and for `crc-ma`,
  `crc-tx` and `crc-national` once a run of each is recorded. The cache has no setting to gate,
  so a big run drawing `bko-direct` on a TableShift or CRC frame waits for this item.
- Parallel attempts: score one free `e12-thin` slice at `--parallel-attempts` 1 and at 4 at one
  commit, and compare `scores.csv`, `fills.jsonl` and the masked logs by sha256 and
  `python -m tests._log_masks`. `runs/e12-1/scores.log` is a second comparison for an arm whose
  code `git diff 481f910 HEAD -- src/bko/baselines` leaves unchanged.
  The same `e12-thin` slice also reads `bayes-net`, so its rows and logs cover the Bayesian
  network speedups.
- Bayesian network frames: compare `bayes-net`'s rows and `arm` line edges, per the baseline
  rule, on `tableshift-id` and `tableshift-ood` once the TableShift archive is under `data/`.
  The unit's PR checks the other frames; these two confirmatory frames wait for this item, so a
  big run drawing `bayes-net` on either waits for it.

**Linux GB10 machine.**

- Distance threads: run one `e10-pilot-thin` `rows` and `privacy` pair at
  `--distance-threads` 1 and at 4 on the GB10 machine, against the pre-change commit there, and
  compare the CSVs by sha256.
- Forest threads: run the `e10-pilot-thin` `panel` (both holdouts) from `runs/e10-38` with its
  rows store at `--forest-threads` 1 and at 4 on the GB10 machine, against the pre-change commit
  there, and compare the scores CSVs by sha256.
- Privacy processes: run one recorded run family's `privacy` at `--processes` 1 and at 4 on the
  GB10 machine, against the pre-change commit there, and compare the CSVs by sha256.
- Bayesian network oracle: on each frame the baselines read, at three seeds, compare the
  learned edges and the drawn rows of the frozen oracle (`tests/_bayes_net_oracle.py`) against
  the current `bayes_net` on the GB10 machine.

Each later runtime unit appends its items to these lists in its own PR.

## Acceptance

- Every compared sha256 is equal, and the PR states each pair.
- A run uses a setting above 1 only after its item passed on that machine type, and a big run
  reading through a landed change that has no setting, on a frame its item names, only after that
  item passed.
- A mismatch names its unit.
