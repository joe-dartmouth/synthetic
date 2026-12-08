---
id: evaluate-stored-fills
title: Keep each arm's fill when score draws it, so rows reads it instead of fitting again
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/rebuilt-rows-store, tooling/run-folders
---

# Keep each arm's fill when score draws it, so rows reads it instead of fitting again

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`rows` rebuilds every arm's fill by scoring the folder again
(ADR [`research/rebuilt-rows-store`](../docs/adr/research/rebuilt-rows-store.md)). For a seeded
synthesizer arm that means fitting the model a second time, so a run pays its synthesizer fits
twice: once in `score` and again in `rows`. A rerun or a regenerated store of a large run pays them
twice again.

## Scope

**In.**

- `score` keeps the digest bytes of every fill it draws, a shortfall's partial fill included, in
  one new run-folder file whose lines name holdout, arm and attempt, each fill's sha256 equal to
  its `arm` line's. The file gets a role in `bko.app.runs.ROLES` and a row in the
  `docs/DEVELOPMENT.md` Runs table (ADR
  [`tooling/run-folders`](../docs/adr/tooling/run-folders.md)), and its writer follows the `rows`
  store's rules: a new file only, no non-finite value.
- `rows` reads a kept fill, refuses one whose sha256 differs from the folder's `arm` line's with
  an identity error, and stores it. It draws a fill only when the folder keeps none for that
  holdout, arm and attempt, so a folder without kept fills rebuilds by drawing.
- ADR [`research/rebuilt-rows-store`](../docs/adr/research/rebuilt-rows-store.md) revised in
  place: what the store binds to when a fill is read rather than drawn, and the identity check
  that stands in for the re-draw.
- The `docs/DEVELOPMENT.md` paragraphs of `score` and `rows` updated to the new file.

**Out.**

- Synthesizers on MPS. The baselines run on the CPU at one thread so a seed gives equal rows (ADR
  [`research/diffusion-baseline`](../docs/adr/research/diffusion-baseline.md), Ruled Out), and a
  kept fill is only as good as the draw that made it.
- Keeping fitted models. Loading a pickled model runs code from a file, and a fill's bytes are
  what every reader needs.
- `trace` and `shared`, which draw fills again through their own paths.
- Changing any recorded run's fills or any `RUNS` entry.

**Findings from planning.**

- On E21's first slice, `runs/e21-1`, scored at commit `23115c4`, the `method=<m> seconds=<s>`
  lines of `scores.log` sum to about 4.9 hours for CTGAN's 10 fits, 4.8 hours for TVAE's 50 and
  1.0 hour for the Bayesian network's 10, of a `score` stage of about 11.5 hours. The same lines
  in `runs/e21-1-rows/scores.log` sum to about 8.6 hours of a `rows` stage of about 15 hours. A
  kept fill removes those fits; the rest of the `rows` stage, rescoring the classifiers, stays.
  Both logs were read on 2026-12-06; the two stages ran under different loads.
- `privacy`, `contradictions <run>`, `representativeness`, `truth`, `syntheval`, `sdnist` and
  `panel` already read the `rows` store.

## Acceptance

- A fixture run's `rows`, over a folder that keeps its fills and with every synthesizer's fit
  replaced by one that raises, stores every fill, each with its `arm` line's sha256.
- A kept fill whose bytes are altered makes `rows` exit 3.
- A folder without kept fills rebuilds by drawing, as the ADR states.
- A kept partial fill is stored with the attempt and the row count its `arm` line names.
- `DRAW_DIGEST` and `ADDED_DIGEST` are unchanged.
- The ADR's Decision is revised and its `updated` bumped; `ROLES` and the Runs table name the new
  file.
- `make check` passes.
