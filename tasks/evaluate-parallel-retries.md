---
id: evaluate-parallel-retries
title: Run a refused arm's retry attempts in parallel and keep the sequential decision
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run a refused arm's retry attempts in parallel and keep the sequential decision

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`fill_arm` (`src/bko/evaluate/filling.py`) tries an arm up to `attempts` times, one after another,
each at its own seed. On a thin removed cell, tvae and bayes-net are refused on every attempt for
a row-limit shortfall, so a holdout waits for all the attempts in turn.

**Findings from planning.** Read from log timestamps on 2026-12-16: in each 10-holdout slice of
`e12-thin` scored, tvae and bayes-net log 4 refusals per holdout (`grep -c 'still lacks'
runs/e12-1/scores.log` gives 80), and those attempts take about half of an `e12-thin` holdout's
time and about a fifth of an E18 holdout's.

## Scope

**In.**

- The attempts of one arm and holdout started together in separate processes, each from its
  training rows and seed alone, then read in attempt order, so the kept fill, the `arm` and
  `refused` lines and the shortfall decision are the ones the sequential loop gives; an attempt
  not needed by that decision is stopped and logs nothing.
- One setting for the number of attempts run at once, default 1, logged.

**Out.**

- Stopping after the first row-limit refusal, which keeps another attempt's fill and so changes
  bytes: a confirmatory run chooses it at registration, if at all.

## Validation before a run

The parallel attempts save wall time only on idle cores and spend the same CPU. Before a big run
uses them, rerun one recorded thin holdout's `score` with them on and compare its `scores.csv`
and `fills.jsonl` rows by sha256 with the recorded ones; the PR states which.

## Acceptance

- Tests with fake arms that refuse, partly fill and fill at given attempts find the same kept
  fill, lines and exit at 1 and at several attempts at once.
- `make check` passes, and the docs match.
