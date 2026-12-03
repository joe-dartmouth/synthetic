---
status: accepted
topic: research
created: 2026-11-26
updated: 2026-12-03
---
# Each fill read against the records its removal took

## Context

A run with a removal (`Experiment.removal`) thins one cell of each holdout's training split
before any arm runs (`bko.evaluate.prepare.prepared`), and every gap-filling arm then adds rows
to that cell. Its downstream scores say whether a classifier gains from the added rows; they do
not say whether the added rows resemble the records the removal took out. Whether a fill's gain
comes from the knowledge it encodes or from the records it copies is a question those scores
leave open; E19 reads its matched controls' fills against the removed records
([`docs/EVIDENCE.md`](../../EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)).
The removed records are the one truth of the thinned cell that no arm saw. A
`rows` store (ADR [`research/rebuilt-rows-store`](rebuilt-rows-store.md)) holds every fill of
a recorded run, checked against the run's log, and the privacy reading already reads a run's
stores, one per slice (ADR [`research/membership-inference-reading`](membership-inference-reading.md)).

## Decision Drivers

* **Must read the fills the run scored**, from its stores, not fills drawn again.
* **Must measure resemblance with a measure the project already reports**, so the reading sits
  beside the replica fidelity a run writes.
* **Must spend no money** and change no run of record.

## Decision

1. **The truth.** For each holdout, the removed records are the training rows the removal took,
   re-derived with `bko.evaluate.prepare.prepared` from the holdout's split; the store's `split`
   line must be the one the data prepares.
2. **The rows read.** Each arm's gap fill of the holdout, read from the store, keeps its rows in
   the removed cell (age band, sex and label). Replica fills are not read.
3. **The measures.** The fidelity measures a run applies to a replica fill
   (`bko.evaluate.run_scores`, through SDMetrics' quality report of `bko.evaluate.fidelity`):
   the column shapes and column pair trends scores, and each column's shape score, of the
   arm's rows in the cell against the removed records as the reference. A fill with fewer than
   two rows in the cell, or a holdout with fewer than two removed records, reads NaN, as a
   replica of fewer than two rows does.
4. **The arms.** Every arm of the run but `real`, whose rows are the removed records, so each
   of its scores is 1. An arm that adds no rows, such as `none`, reads NaN with its row count 0.
5. **The runs.** A run with no removal is refused: it has no removed records. The stores are
   bound to the named run, or its slices, by the privacy reading's checks (`read` of
   `bko.evaluate.privacy_stores`), and a store of another run is refused.
6. **The output.** One CSV row per holdout, arm and measure, with each column's shape on its own
   row; [`docs/DEVELOPMENT.md`](../../DEVELOPMENT.md#evaluation) holds the columns and log lines.
   The reading judges no criterion.

## Rationale

The removed records are the cell's records before the removal, less those the removal kept, so a
fill that resembles them restores what the removal took; that is the resemblance the question
asks about. Reusing the replica's fidelity measures keeps one definition of resemblance in the
project: a reader who knows what a replica's column shapes score means knows what this one
means, and SDMetrics' report already sets its thresholds so the same column pairs count every
time. The cell's sex and label are constant in both tables, so their column shapes read 1 for
every arm, and `age` varies only within the cell's band; the other columns carry the contrast,
which is why each column's shape is written beside the overall scores. Reading the stores
through the privacy reading's checks scores exactly the fills the run's `arm` lines hash.

## Consequences

**Gained**: a free reading, per holdout and arm, of how closely each fill restores the records
its removal took, in the units of the replica fidelity the run already reports.
**Accepted**: each E6 holdout removes over a thousand records, but some arms add few rows or
none in the removed cell, so their scores are noisy or blank; the reading is descriptive and
carries no interval. At a removal fraction below 1 the kept records stay in the training split, and an arm
that copies them can read close to the removed records without having seen them.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A new distance between the fill and the removed records | A second definition of resemblance beside the replica fidelity the project already reports; see Rationale | 2026-11-26 |
| Scoring the fill against the retained cell | The retained records are what every arm saw, so resemblance to them measures copying, which the privacy reading already reads, not restoration | 2026-11-26 |
| Reading replica fills | A replica fill answers the whole training split's shape, not the removed cell | 2026-11-26 |

## Enforcement

- Owner: `src/bko/evaluate/truth.py` (`truth_scores`, `truth`), `src/bko/evaluate/prepare.py`,
  `src/bko/evaluate/fidelity.py` (`report_scores`), `src/bko/evaluate/privacy_stores.py`
  (`read`, `checked`)
- Pinned by: `tests/test_evaluate_truth.py` (identical rows score 1, a shifted two-code column
  reads the complement of its total variation distance, fewer than two rows read NaN and two on
  each side are scored, the reference is each holdout's removed records and the arm's rows lie
  in the removed cell, `rows` counts the arm's rows in the cell, `column-shapes` is the mean of
  its column shapes, a run with no removal refused, a store of another run or whose split line
  the data does not reproduce refused, the run required, `real` left out, the CSV and log
  contract, a short arm logged at INFO with its cause and a NaN score with enough rows at
  WARNING); `tests/test_evaluate_fidelity.py` (`report_scores` reads a missing property or
  column as NaN)

## Reversal Conditions

**The replica's fidelity measures change**: `bko.evaluate.fidelity.MEASURES` no longer names the
column shapes and column pair trends scores. **A run removes records outside one cell**:
`Experiment.removal` names more than one cell, so the removed records are not one cell's.

## Related

- [The membership-inference reading of a stored run](membership-inference-reading.md)
- [A recorded run's rows are rebuilt once and stored](rebuilt-rows-store.md)
- [The E1 evaluation protocol](e1-evaluation-protocol.md)
