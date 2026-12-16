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
into slices as `score` can. Its holdouts are independent, so the run family's reading waits on
one core while the machine has others free.

## Scope

**In.**

- A process pool over holdouts inside one `privacy` call, with one setting for the process count,
  each holdout's rows written in holdout order and each holdout's log lines buffered and written
  together in holdout order, so the CSV and the log keep the order one process gives.
- The same for `truth` and `representativeness` only if the pool is shared code and their tests
  show it costs nothing.

**Out.**

- Changing what any reading measures.

## Acceptance

- A test runs one small run family at one and at several processes and finds the CSV bytes equal.
- `make check` passes.
