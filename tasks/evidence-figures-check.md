---
id: evidence-figures-check
title: Check EVIDENCE's Result figures against their run folders
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: tooling/evidence-hash-check
---

# Check EVIDENCE's Result figures against their run folders

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

A Result figure in [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) is read by no test. `runs/` is
gitignored, so the gate cannot read it. With E13's flagged Brier contrast rewritten as
`+0.027046 [-0.038030, +0.016062]`, a sign and a bound flipped, every test file under `tests/`
that names `EVIDENCE` still passes. The opt-in check of ADR
[`tooling/evidence-hash-check`](../docs/adr/tooling/evidence-hash-check.md) proves each cited
file's sha256, not the figures drawn from those files.

## Scope

**In.**

- Each checked figure re-derived through an argument list written in the test file, called in
  process against its run folder, and compared with the register's text.
- The check carries the `evidence` marker, so it runs only under `--evidence`.
- The ADR gains a Decision for the figure check.

**Out.**

- Running a command parsed from the markdown.
- A shell, and any write under `runs/`.

## Acceptance

- A defect fixture per break: a changed sign, a changed bound, a figure with no run folder.
- `make check` passes, and the docs match.
