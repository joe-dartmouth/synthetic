---
id: paper-freeze-rerun
title: Reproduce every cited figure from one frozen commit
status: blocked
depends_on: paper-scarcity-results
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Reproduce every cited figure from one frozen commit

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The paper's figures come from runs at several tags. One frozen commit makes every figure
reproducible from one checkout.

## Scope

**In.**

- An annotated tag on the frozen commit.
- Every run the manuscript cites, run again from scratch at that tag on its arm's machine: a free
  run through `queue`, a paid arm through `score --replay` of its log, so nothing is spent. Each
  goes to a new run folder, and the folder of record stays.
- A Runs row per rerun in its `docs/EVIDENCE.md` entry, and each cited figure's change.

**Out.**

- Replacing a confirmatory run of record, which is the one at its registration tag. The rerun
  beside it is a reproduction and is labelled so.
- Any code change after the freeze tag.

**Findings from planning.**

- The unit is optional and runs only on the user's word, since the comparator fits take days to
  weeks per tool.
- Replay refuses a request that differs from its log (ADR
  [`research/call-log-replay`](../docs/adr/research/call-log-replay.md)). A paid arm whose calls
  changed since its log is recorded as not replayable and is not paid for again.

## Acceptance

- Each rerun figure is recorded beside the figure it reproduces.
- `make check` passes.
