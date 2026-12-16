---
id: evaluate-parallel-privacy
title: Read a privacy run's holdouts in parallel processes
status: blocked
depends_on: evaluate-fast-distances
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Read a privacy run's holdouts in parallel processes

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`privacy` reads a whole run family in one process, holdout after holdout, and it cannot be cut
into slices as `score` can: `read` takes every holdout seed (`src/bko/evaluate/rows_read.py`).
Its holdouts are independent, so a run family's reading waits on one core while others sit free.
It follows [`evaluate-fast-distances`](evaluate-fast-distances.md), since both change
`bko.evaluate.membership` and share one thread budget.

## Scope

**In.**

- A pool of processes over holdouts inside one `privacy` call, with an explicit start method, so
  every machine runs it alike; a worker initializer that applies the thread pin
  (`bko.core.child.THREADS` and `threadpool_limits`), configures logging as the parent does, and
  loads each store once; and each task sending a holdout id alone.
- Results taken in holdout order: each holdout's CSV rows and log lines are returned to the
  parent and written in holdout order, so the CSV and the log keep the bytes one process gives,
  apart from their timing fields; one progress line per holdout on completion tells the operator
  how far it got.
- One process count setting, default 1, logged on a line of its own, and the kernel's threads set
  to 1 when it is above 1.
- On failing holdouts, each failure logged with its holdout id, the first in holdout order raised
  as today, and no partial CSV left behind.
- The `privacy` entries of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) and `AGENTS.md`
  Commands, for the setting.

**Out.**

- Changing what any reading measures.
- `truth` and `representativeness`, which take minutes a run.

## Validation before a run

Required before a big run reads with it: rerun one recorded run family's `privacy` at several
processes and compare its CSV by sha256 with the recorded one, on each machine type that will run
it. The PR states which.

## Acceptance

- Tests over a small run family with two `--rows` stores: the CSV and the log, timing fields
  aside, are byte-equal at 1 and at several processes, under each start method; with an early
  holdout made slow, so completion order differs; at 1, 2 and more processes than cores, repeated; with fewer holdouts than processes and with
  one holdout; and a failing worker gives the serial run's error and exit code and leaves no CSV.
- `make check` passes, and the docs match.
