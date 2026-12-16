---
id: ontology-parse-cache
title: Cache the parsed ontology releases between processes
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Cache the parsed ontology releases between processes

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Every `bko.evaluate` process parses the pinned MONDO and HPO releases with pronto
(`load_releases` in `src/bko/ontology/releases.py`) before its first holdout. A batch starts
thousands of such processes.

**Findings from planning.** Profiled with cProfile on 2026-12-16 at commit `0e3bace`: one
`e23-syntheaa` holdout took about 1 s after about 20 s of start-up, nearly all of it this parse.

## Scope

**In.**

- The loaded hierarchy that `load_releases` returns, cached under `data/` and keyed by each
  release's sha256, the pronto version and the cache format, rebuilt when any key differs, and
  read in place of the parse.

**Out.**

- Changing which releases are pinned or what is read from them.

## Validation before a run

None beyond the gate: a test compares the cached hierarchy with a fresh parse, and the `versions`
line names the same releases. A run after it lands needs no separate check.

## Acceptance

- A test builds the cache from a fixture release, reads it back equal to the parse, and rebuilds
  it when a key changes.
- `make check` passes, and the docs match.
