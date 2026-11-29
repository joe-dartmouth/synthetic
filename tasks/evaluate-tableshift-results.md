---
id: evaluate-tableshift-results
title: Run the TableShift readmission runs and read them beside its Table 7
status: ready
depends_on: --
blocks: paper-novelty
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run the TableShift readmission runs and read them beside its Table 7

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

ADR [`research/tableshift-comparison`](../docs/adr/research/tableshift-comparison.md) records the
split, and the [P1 entry](../docs/EVIDENCE.md#p1-tableshift-readmission-split) of
`docs/EVIDENCE.md` holds the Configuration. This unit runs `p1-id-partial` and `p1-ood-partial`
as their ten two-holdout slices, joins each run's slices with `merge`, reads accuracy with
`accuracy`, and records what they show beside TableShift's published baselines.

`RUNS` holds `p1-id-partial` (dataset `tableshift-id`) and `p1-ood-partial` (dataset
`tableshift-ood`), both `bko.evaluate.runs_published.P1_PARTIAL`, P1 with
`Experiment.partial_replica` set, and each one's slices `<run>a` to `<run>e`, two consecutive
holdouts each (`bko.evaluate.named_run.holdout_slices`). The registered runs `p1-id` and `p1-ood`
cannot complete: runs `p1-1` and `p1-2` each exit 2 on holdout 0, when TVAE's replica fill falls
short of TableShift's rare cells on all 5 attempts and is refused (P1 Runs). ADR
[`research/e1-evaluation-protocol`](../docs/adr/research/e1-evaluation-protocol.md) holds the
partial-replica rule and what each reader does with a partial replica, and
[`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation) the `shortfall` and `replica-short`
line formats.

## Scope

**In.**

- Run the slices `p1-id-partiala` to `p1-id-partiale` and `p1-ood-partiala` to
  `p1-ood-partiale` from a detached worktree, as
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation) gives the steps for the arms the
  runs name.
- `merge p1-id-partial` and `merge p1-ood-partial` over each run's five slices' `scores.csv`.
- `accuracy p1-id-partial` and `accuracy p1-ood-partial` over each merged `scores.csv`.
- The EVIDENCE entry's Runs, Result and Read against, beside TableShift's Table 7. The Result
  records, per holdout and arm, each partial fill's short cells and their missing rows, read
  from the `shortfall` lines, and each partial replica's row count beside the rows it asked,
  with the `replica-short` rows of `scores.csv` naming each partial holdout.

**Out.**

- Any change to the split, an arm or a reading.

## Acceptance

- The entry's status is `complete`.
- The entry's Read against compares with TableShift's Table 7.
- Each run's sha256 is recorded.
- The Result names every partial replica, so none reads as a full copy of the training cells.
- `make check` passes.
