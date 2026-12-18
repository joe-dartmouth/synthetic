---
id: evaluate-runtime-validation
title: Check each landed runtime unit against recorded bytes before a big run reads with it
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/cross-run-reuse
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
- Bayesian network frames: the speedup's PR compared the frozen oracle
  (`tests/_bayes_net_oracle.py`, the pre-change code) with `bayes_net` on this Mac, edges and a
  2,000-row draw's sha256 on holdout 0's training split at seeds 0, 1 and 2, on every frame a
  registered run scores: `uci`, `synthea`, `diabetes`, `diabetes-codes`, `diabetes-supported`,
  `tableshift-id`, `crc-ma`, `crc-tx` and `crc-national`, and through them `diabetes-auto-lexical`,
  `diabetes-auto-local`, `diabetes-permuted`, the three `diabetes-codes` variants and
  `tableshift-ood`, whose frame and training split equal one of those. All were equal. A frame a
  later run adds waits for the same comparison before a big run draws `bayes-net` on it.
- Bayesian network end to end: rerun `score` on one free recorded `e12-thin` slice at the
  speedup PR's merge parent and at `main` into fresh folders, and compare `scores.csv`,
  `fills.jsonl` and the masked logs by sha256 and `python -m tests._log_masks`.
- Run queue: run one small registered family end to end through `queue run`, kill one job and
  resume, and compare the family's `scores.csv`, `fills.jsonl` and reading CSVs by sha256 with the
  same family run by hand. Also score one free `e12-thin` slice alone and under the queue and
  compare `scores.csv`, `fills.jsonl` and the masked logs by sha256 and
  `python -m tests._log_masks`; read each torch arm's fit seconds from its
  `fit holdout= fill= method= seconds=` line in the score log (INFO), which times the fit and no
  draw, and TabDDPM's timer includes its encoding. The PR states each arm's fit seconds alone and
  under the queue beside the sha256 pairs, as the record of what running fits together costs each
  fit.
- Cross-run reuse: read `e12-thina`'s `panel` at the landed commit as a source; run
  `b6-arf-thina`'s `panel` in full and with `--reuse`; the two `scores.csv` sha256s are equal;
  record the seconds saved beside the slice's whole `panel` time (measure the remaining gain).

**Linux GB10 machine.**

- Distance threads: run one `e10-pilot-thin` `rows` and `privacy` pair at
  `--distance-threads` 1 and at 4 on the GB10 machine, against the pre-change commit there, and
  compare the CSVs by sha256.
- Forest threads: run the `e10-pilot-thin` `panel` (both holdouts) from `runs/e10-38` with its
  rows store at `--forest-threads` 1 and at 4 on the GB10 machine, against the pre-change commit
  there, and compare the scores CSVs by sha256.
- Privacy processes: run one recorded run family's `privacy` at `--processes` 1 and at 4 on the
  GB10 machine, against the pre-change commit there, and compare the CSVs by sha256.
- Bayesian network oracle: run `bayes_net` on the frames the Mac item names, at seeds 0, 1 and
  2, on the GB10 machine, against the pre-change commit there (the frozen oracle,
  `tests/_bayes_net_oracle.py`), and compare the learned edges and the drawn rows by sha256.
- Run queue: run one registered family that has a bench arm through `queue run` with `--gpus 1`
  on the GB10 machine, kill one job and resume it, then check that no bench child process is left
  (the comparators' children run in their own sessions, so a SIGKILL can leave one), and compare
  the family's `scores.csv`, `fills.jsonl` and reading CSVs by sha256 with the same family run by
  hand against the pre-change commit there.
- Cross-run reuse: the Mac item on the GB10 machine, with its own source reading there; a Mac
  sha256 is never compared with a GB10 one.

Each later runtime unit appends its items to these lists in its own PR.

## Acceptance

- Every compared sha256 is equal, every compared edge list is equal, and the PR states each
  pair.
- A run uses a setting above 1 only after its item passed on that machine type, and a big run
  reading through a landed change that has no setting, on a frame its item names, only after that
  item passed.
- A mismatch names its unit.
