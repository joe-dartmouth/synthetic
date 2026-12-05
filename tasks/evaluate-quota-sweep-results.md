---
id: evaluate-quota-sweep-results
title: Run the quota sweep and read representativeness and recall per count
status: ready
depends_on: --
blocks: evaluate-composite-arm, paper-novelty
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/share-based-quota
---

# Run the quota sweep and read representativeness and recall per count

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Whether the recommended count makes a cell representative, and what it costs or buys in recall,
is an empirical question. `RUNS` holds the sweep, E21
([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal);
ADR [`research/share-based-quota`](../docs/adr/research/share-based-quota.md)); this unit runs it.

## Scope

**In.**

- The sweep's runs and readings for every arm at every count. The arms are those of the E6
  family of [E12](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal), all
  free; no paid Messages arm runs.
- The [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry's Runs, Result and Read against.

**Out.**

- Counts not registered.

**Findings from planning.**

- The runs, their slices, the fixed fill they read against and the privacy reference arm:
  [`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal),
  E21's Configuration. The fixed fill `compare --beside` reads is E12's merged `runs/e12-21`
  and `runs/e12-22`
  ([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal), E12's
  Runs).
- The `quota-rule` line, the `representativeness` command and its columns:
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation). How far each count sits from the
  fixed fill at holdout 0: ADR
  [`research/share-based-quota`](../docs/adr/research/share-based-quota.md), Rationale.

## Acceptance

- The entry is `complete`, with the representativeness measure and recall at each count per arm.
- The Result selects the supported rule by ADR
  [`research/share-based-quota`](../docs/adr/research/share-based-quota.md) Decision 11, showing
  each rule's gap and recall-interval tests and its mean `asked`, or records that none passes.
- `make check` passes.
