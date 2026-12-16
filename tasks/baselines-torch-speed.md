---
id: baselines-torch-speed
title: Profile and speed up the torch baselines' own code with the same rows
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Profile and speed up the torch baselines' own code with the same rows

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

tvae, ctgan and tabddpm are among the costliest arms per holdout. tvae and ctgan are SDV
synthesizers (`src/bko/baselines/synthesizers.py`), whose encoding, batching and decoding run
inside SDV; the repository owns their rejection `fill` loop around `sample`. tabddpm
(`src/bko/baselines/diffusion.py`) owns its encoding too. Each trains on `TORCH_THREADS` threads
so a seed gives the same rows on one machine and lock.

**Findings from planning.** Read on 2026-12-16 from the log timestamps of the `e12-thin` slices
(`runs/e12-1` to `runs/e12-10`) and the E18 `ten` slices: each of the three took a large share of
a holdout's time. Their code has not been profiled.

## Scope

**In.**

- A profile of one fit and draw per tool on an `e12-thin` holdout, recorded in the PR with its
  command; the profile decides the target.
- Changes in the repository's own code that keep every row: the `fill` loop, stratum keys and
  decoding for tvae and ctgan, and tabddpm's encoding, with each tensor's memory layout and every
  torch call in the same order, and no array a tensor shares through `from_numpy` written after.

**Out.**

- Patching SDV, more threads, MPS or CUDA, mixed precision or compilation, each of which changes
  rows or leaves the repository.

## Validation before a run

Required. Torch's results change with a tensor's memory layout even at one thread. Before any run
uses the change, compare each tool's drawn rows with the current code's on every frame a
registered run uses, at several seeds, on each machine type that will run it, and rerun `score`
on one free recorded `e12-thin` slice and compare its sha256s; the PR states both.

## Acceptance

- A test runs each tool's current code, frozen in `tests/`, and the new code in one process on
  fixture frames with mixed categorical and continuous fields, missing values and a thin-cell
  shortfall, at several seeds, and finds equal rows; it records nothing per machine.
- `make check` passes, and the docs match.
