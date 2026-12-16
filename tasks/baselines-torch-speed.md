---
id: baselines-torch-speed
title: Profile and speed up the torch baselines' data handling with the same rows
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Profile and speed up the torch baselines' data handling with the same rows

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

tvae, ctgan and tabddpm (`src/bko/baselines/synthesizers.py`, `src/bko/baselines/diffusion.py`)
are among the costliest arms per holdout. They train on `TORCH_THREADS` threads so a seed gives
the same rows on one machine, so their training loop cannot take more threads or another device
without changing rows; the work around it, encoding, batching and decoding, can still be cut.

**Findings from planning.** Read from log timestamps on 2026-12-16: on `e12-thin` and `e18-ten`,
each of the three took a large share of a holdout's time. Their code has not been profiled.

## Scope

**In.**

- A profile of one fit and draw per tool, recorded in the PR.
- Changes outside the training arithmetic that keep every row: encoding the training frame once
  per holdout, avoiding copies between pandas and torch, and decoding in bulk.

**Out.**

- More threads, MPS or CUDA, mixed precision or compilation, each of which changes rows and so
  would be a new arm name.

## Validation before a run

Required. Torch's results can change with a tensor's memory layout or a different call order even
at one thread. Before any run uses the change, compare each tool's drawn rows with the current
code's on every frame a registered run uses, at several seeds, byte for byte, and rerun one
recorded holdout's `score` and compare its sha256s; the PR states both.

## Acceptance

- A test, with each tool's current rows on fixture frames recorded as golden fixtures under
  `tests/`, finds equal rows at several seeds.
- `make check` passes.
