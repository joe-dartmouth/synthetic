---
id: evaluate-parallel-retries
title: Run a free arm's retry attempts in parallel and keep the sequential decision
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run a free arm's retry attempts in parallel and keep the sequential decision

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`fill_arm` (`src/bko/evaluate/filling.py`) tries an arm up to `attempts` times, one after another,
each at its own seed; on a gap fill the last attempt keeps a partial fill. On a thin removed cell,
tvae and bayes-net retry for a row-limit shortfall on every attempt before the last, so a holdout
waits for every attempt in turn.

**Findings from planning.** Read on 2026-12-16: `grep -c 'still lacks' runs/e12-1/scores.log`
gives 80, which is 10 holdouts, 2 arms and 4 retries each, before each arm's fifth attempt keeps a
partial fill (`Experiment.attempts` is 5). From the log timestamps, those retries take about half
of an `e12-thin` holdout's time and about a fifth of an E18 holdout's.

## Scope

**In.**

- For an arm whose runner is free, in-process and determined by its training rows and seed alone
  (the in-lock baselines), the attempts of one holdout started together in separate processes,
  each child setting `CURRENT_FILL` itself, then read in attempt order, so the kept fill, the
  `arm` and `retry` lines and the shortfall decision are the ones the sequential loop gives.
- An attempt the decision does not need stopped with `Process.terminate()` and logged as
  stopped; a tool or contract error from any finished attempt logged and raised as the
  sequential loop raises it; one line per arm with attempts started, kept and stopped and the
  wall seconds.
- One setting for the attempts run at once, default 1, bounded by a memory ceiling since each
  attempt can draw up to `MAX_DRAWN_ROWS` rows, logged on a line of its own, outside the `data`, `versions` and `experiment` lines that `merge` compares, so slices read at different settings still join.
- The `score` and `launch` entries of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) and
  `AGENTS.md` Commands, for the setting.

**Out.**

- Paid arms (`bko.evaluate.experiment.PAID_ARMS`) and replaying runners, which stay sequential:
  parallel calls would spend on attempts the loop never makes and break the dispatch order ADR
  [`research/call-log-replay`](../docs/adr/research/call-log-replay.md) pairs calls by, and the
  stored-replay runner counts its attempts per instance.
- Stopping after the first row-limit retry, which keeps another attempt's fill and so changes
  bytes: a confirmatory run chooses it at registration, if at all.

## Validation before a run

Required. The parallel attempts save wall time only on idle cores and spend the same CPU. Before a
big run uses them, rerun `score` on one free recorded thin slice (an `e12-thin` slice, which has no
paid arm) with them on, and compare its `scores.csv` and `fills.jsonl` by sha256 and its log with
timing fields masked against the recorded ones; the PR states which slice.

## Acceptance

- Tests with picklable fake arms that retry, partly fill, fill, raise or are killed at given
  attempts, with completion order forced by events, find the same kept fill, lines and exit at 1
  and at several attempts at once, including every attempt retried and more attempts than
  cores, and leave no process behind; a paid or replaying runner stays sequential.
- A slice scored with the setting at 1 and one at several merge.
- `make check` passes, and the docs match.
