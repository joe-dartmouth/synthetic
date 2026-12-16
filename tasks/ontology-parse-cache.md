---
id: ontology-parse-cache
title: Cache the loaded ontology releases between processes
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Cache the loaded ontology releases between processes

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Every `bko.evaluate` process loads its ontology releases (`load_releases` in
`src/bko/ontology/releases.py`: OBO through pronto and fastobo, OWL through ROBOT, and the CWE,
VERIS and OccO readers) before its first holdout, and a batch starts many such processes. ADR
[`research/ontology-mapping-design`](../docs/adr/research/ontology-mapping-design.md) owns the
loader and already reuses a converted file between loads.

**Findings from planning.** Profiled with cProfile on 2026-12-16 at commit `0e3bace`: one
`e23-syntheaa` holdout took about 1 s after about 20 s of start-up, nearly all of it loading.

## Scope

**In.**

- The `Ontology` values `load_releases` returns, cached under `data/` in JSON, never pickle, keyed
  by each release file's sha256 as read on disk, the ROBOT jar's sha256, the pronto and fastobo
  versions and a digest of the loader and reader modules, rebuilt when any key differs.
- Each cache written to a temporary file made with `mkstemp` and moved into place, a corrupt or
  unreadable cache rebuilt with a warning, and every load logging the same `parser` and `release`
  lines as a fresh parse plus a hit, miss or rebuild line with the cache's size and sha256.
- The ADR's loader decision edited in place and its `updated` bumped; the cache's file in
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#data).

**Out.**

- Changing which releases are pinned or what is read from them.

## Validation before a run

None beyond the gate: tests compare the cached values with a fresh parse field by field
(`Ontology` compares by identity), and the logged `release` lines are equal on a hit, so a run
after it lands needs no separate check.

## Acceptance

- Tests, in `tmp_path` on fixture releases: the cache read back equals the parse name, version
  and terms field by field; a changed key rebuilds it; a truncated cache rebuilds with a warning;
  processes started together leave one whole cache; and a hit logs the fresh parse's lines.
- The ADR is revised and its `updated` bumped; `make check` passes, and the docs match.
