---
id: evaluate-run-queue
title: Run registered run families through a tracked queue on several machines
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run registered run families through a tracked queue on several machines

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The upcoming units run many run families, each a chain of stages (`score`, `rows`, `panel`, then
`privacy`, `truth` and the other readings), across this project's Macs and the Linux GB10
machines. The only queue that has run such a chain lives outside the repository, with its plan
written by hand per batch. A tracked queue built from `RUNS` lets each machine take whole runs
as its resources allow, without a hand-written plan per batch.

## Scope

**In.**

- A queue whose jobs are built from `bko.evaluate.named_runs.RUNS` and `wholes_of`: each slice's
  `score` with `--fills`, and `--fits` for a bench arm, then `rows` and `panel`; each family's
  merge and family readings once its slices are done.
- Resource classes: CPU slots, a weight for a multi-threaded fit, and one GPU slot per CUDA
  machine, so one GPU fit runs at a time per GPU.
- A machine tag per job, so both slices of a run run on one machine, since `merge` refuses
  slices whose `versions` lines differ; a guard that refuses a worktree at another commit than
  the queue's tag; and resuming after a stop without repeating a finished stage.
- The commands and hazards in [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md).

**Out.**

- Paid runs, which `launch` runs.
- Moving jobs between machines over the network: each machine runs its own queue over its own
  clone.

## Acceptance

- Tests build the job graph for a registered family and its slices, and run a fake chain to its
  end, including a resume after a killed job.
- `make check` passes.
