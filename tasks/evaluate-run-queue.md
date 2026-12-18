---
id: evaluate-run-queue
title: Run registered run families through a tracked queue on several machines
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: tooling/run-queue
---

# Run registered run families through a tracked queue on several machines

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The upcoming units run many run families, each a chain of stages (`score`, `rows`, `panel`, then
`privacy`, `truth` and the other readings), across this project's Macs and its CUDA machines. No
tracked queue runs such a chain, so each batch needs a plan written by hand. A queue built from
`RUNS` lets each machine take whole runs as its resources allow.

## Scope

**In.**

- A queue whose jobs are built from `bko.evaluate.named_runs.RUNS`, inverting `wholes_of` to find
  a whole run's slices: each slice's `score` with `--fills`, and `--fits` for a bench arm, then
  `rows` and `panel`; each family's merge and family readings once its slices are done.
- Refusing any run with an arm in `bko.evaluate.experiment.PAID_ARMS`: a paid run starts with
  `launch` alone.
- Resource classes: CPU slots, a weight for a multi-threaded fit, and one GPU slot per CUDA
  machine, so one GPU fit runs at a time per GPU.
- A machine tag per job, so both slices of a run run on one machine, since `merge` refuses slices
  whose `versions` lines differ; a guard that refuses a worktree at another commit than the
  queue's tag or with a dirty tree.
- Per-job state per machine (queued, running, complete, failed, skipped after a failed dependency,
  refused, with pid and its start time, slice, exit code or signal and log path), a status view
  of it, and a check that marks a running job whose process, matched by pid and start time, is
  gone.
- Each output written to a temporary file made with `mkstemp` and moved into place, with a completion marker last,
  so a resume repeats a killed stage and skips a finished one; job commands run as argument
  lists, never through a shell.
- The commands and hazards in [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) and an `AGENTS.md`
  Commands entry.

**Out.**

- Moving jobs between machines over the network: each machine runs its own queue over its own
  clone.

## Validation before a run

Required before it runs a real batch: run one small registered family end to end through the queue
on one machine, kill one job and resume, and compare the family's `scores.csv`, `fills.jsonl` and
reading CSVs by sha256 with the same family run by hand.

On this Mac, also score one free `e12-thin` slice alone and under the queue, and read each torch
arm's fit seconds from its `fit holdout= fill= method= seconds=` line, which the score log holds at
INFO. The line times the fit and no draw, and TabDDPM's timer includes its encoding. The PR states
each arm's fit seconds alone and under the queue beside this unit's Acceptance, as the record of
what running fits together costs each fit.

## Acceptance

- Tests check a registered family's job graph against literal expected job lists, and run fake
  chains of real child processes, with no API call: to their end; through a resume after a
  SIGKILL; past a failed job, whose dependants do not run; with a half-written output, which is
  rerun; with a merge refused while a slice is unfinished; with two GPU jobs and one GPU slot;
  and with a paid run, a stale lock and a worktree at another commit each refused.
- A new ADR under `docs/adr/tooling/` records the queue's design.
- `make check` passes, and the docs match.
