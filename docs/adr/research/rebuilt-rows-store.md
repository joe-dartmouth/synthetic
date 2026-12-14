---
status: accepted
topic: research
created: 2026-11-05
updated: 2026-12-14
---
# A recorded run's rows are rebuilt once, checked against its log, and stored with their hash

## Context

A reading that scores a recorded run's arms again, or measures its added rows, needs the rows each
arm added on every holdout. A Messages arm's rows cannot be drawn again (ADR
`research/call-log-replay`), and a seeded baseline's rows cost compute to regenerate on every
holdout. A reading that rebuilt them itself would repeat that cost per reading and could drift from
the run's rows without notice. Each folder's `scores.log` already names every arm's rows by
sha256, so one rebuild can be checked against it and kept.

## Decision Drivers

* **Must fit each synthesizer once**, so `rows` and every later reading read files and regenerate
  no fill a synthesizer drew.
* **Must make no API call**, reading only what the folder holds.
* **Must bind the rows to the run's log**, so a store written from other code or data is refused.
* **Must let a reader verify a fill by hand**, with no code of the repository.

## Decision

- `python -m bko.evaluate rows <run> --folder <f> --rows <path>` rescores a recorded folder
  through `bko.evaluate.shared.rescore`, at the folder's own models. It makes no API call.
- After a holdout passes identity checks 3 and 4 and the strict check 7, the command appends every
  fill of that holdout to the store. The strict check 7, with `rows` admitting held-out keys only,
  and its 50,000-row exception are stated in ADR `research/shared-test-split-reading`.
- The store is one `rows.jsonl` per output folder: a header line, then one line per fill of every
  arm with an `arm` line, `real` included, gap and replica. Keys are sorted, and each holdout's
  lines go out in one write, then the file is flushed and synced to disk. The header is
  `{"kind":"header","schema":1,"run":<run>,"folder":<folder name>,"log_sha256":<sha256 of the
  folder's scores.log>,"data":<digest>,"frame":<name>}`. A fill line is
  `{"kind":"rows","holdout":h,"arm":<the arm line's arm, "<a>" or "<a>-replica">,"attempt":k,"added":n,"sha256":s,"csv":<digest bytes>}`.
  The `csv` is the text that `bko.evaluate.data.digest` hashes, and its sha256 equals the line's
  `sha256` and the folder's `arm` line's.
- The writer refuses a non-finite value, NaN included, a fill whose `arm` line is not the
  folder's, and a holdout and arm already stored. No fill holds NaN, because UCI drops incomplete
  records (`bko.datasets.uci`), so a NaN is a contract break. The command refuses a `--rows` path
  that exists, or whose directory does not, before it reads any file. The writer creates the file
  with mode 0600 and `O_EXCL` when the first holdout passes its checks, and syncs its directory,
  so a folder refused before then leaves no store; it writes a holdout's lines only after its
  checks pass.
- A reader binds on the header's `run`, `data` and `frame`, `log_sha256` and the folder name,
  and requires one fill line for each of the folder's `arm` lines, so a store whose run stopped
  early is refused. It refuses a file that is not UTF-8, a line that is not a JSON object, and a
  fill line that lacks a field, whose `holdout`, `attempt` or `added` is not a non-negative
  integer, or whose `arm`, `sha256` or `csv` is not text. It checks that `sha256(csv)` equals the line's `sha256` and the
  folder's `arm` line's, that `added` is the row count, that the CSV reads at `frame.dtypes` with
  exactly `frame.columns`, and that
  `digest(pd.read_csv(io.StringIO(csv), index_col="record_id", dtype=frame.dtypes,
  float_precision="round_trip", keep_default_na=False, na_values=[""]))` equals `sha256`, so
  only an empty cell reads as missing.
- A hand check needs only `jq` and `shasum`:
  `jq -j 'select(.kind=="rows" and .holdout==0 and .arm=="ctgan") | .csv' rows.jsonl | shasum -a 256`
  prints the sha256 of the folder's `arm holdout=0 arm=ctgan` line.
- A baseline's partial fill that the folder's `fills.jsonl` does not hold, a replica's under
  `Experiment.partial_replica` included (ADR
  [`research/e1-evaluation-protocol`](e1-evaluation-protocol.md)), is re-drawn through the
  harness's own fill, so its rows hash to its `arm` line's sha256 and its `shortfall` lines are
  logged again. A kept partial fill returns its stored rows at its `arm` line's attempt and logs
  no `shortfall` line.
- `python -m bko.evaluate score --fills <path>` keeps each fill a kept arm draws, in `fills.jsonl`:
  one line per fill, in `rows.jsonl`'s fill-line format under a header whose `role` is `fills`,
  carrying the `run`, `data` and `frame` the `rows` header binds on. A fill is kept when its arm,
  less any replica suffix, is in none of `bko.evaluate.run_folder.BKO`, `REAL_ARM` and
  `bko.evaluate.fill_store.REGENERATED`; `bko.evaluate.fill_store.kept_arm` holds the rule. The
  file is created at the first kept fill, so a run with none leaves no file. The writer follows
  the `rows` store's rules: a new file only, mode 0600, no non-finite value. A fill that fails its
  identity check stops `score`, a contract break. A write that fails with `OSError`, a full disk
  say, logs a WARNING and stops the file, cut back to the holdouts synced before it, and the run
  finishes; `rows` draws the fills the file lacks.
- `rows` reads a kept fill from the folder's `fills.jsonl` and binds it by its sha256, which must
  equal its `arm` line's. A mismatch, or a header naming another run, data digest or frame, is an
  identity error, exit 3. `rows` draws only a (holdout, arm) the file holds no line for, and a
  folder with no `fills.jsonl` draws every fill. It logs how many fills it read and drew, and
  how many kept lines it never read, at WARNING when any is unread. A kept partial fill is stored
  at its `arm` line's attempt and row count, and a kept fill at a later attempt replays that
  attempt's refusals.
- The panel's shortfall WARNING lines are not reproduced, because a stored fill does not run the
  generator again.

## Rationale

`rescore` already rebuilds each arm's rows through the code that scored the run and refuses a
folder whose lines disagree, so a store written inside it inherits those checks. Writing only after
a holdout's strict check 7 passes keeps a fill from a rescore that no longer reproduces the folder
out of the store. Holding the CSV text, whose hash the log already records, lets a reader verify a
fill without the repository, and the round-trip read check shows the text parses back to the same
frame. Binding on the log's sha256 ties the store to one run of record.

A synthesizer's fill is already in hand when `score` draws it, so keeping it costs one write of
bytes the run holds, and `rows` then fits no synthesizer again. Binding a kept fill by its `arm`
line's sha256 gives it the same check a drawn fill gets. The BKO arms' rows are in the candidates
file, `real` adds the removed rows, and the regenerated arms add none, so keeping their fills
would store nothing a reader lacks. A fills write that fails leaves the run going because the
file only saves compute: losing a paid run to it would cost far more than drawing its fills
again.

## Consequences

**Gained**: every later reading of the run's added rows reads one file, with no regeneration and no
API call, and a fill is checkable by hand; `rows` over a folder with `fills.jsonl` fits no
synthesizer for a kept fill.
**Accepted**: the store holds every holdout's rows as text, so it is large; it is rebuilt only at a
commit whose rescore reproduces each `arm` line; a run whose log lacks an `arm` line for a fill
cannot be stored. A kept arm's rows sit on disk twice, in `fills.jsonl` and again in `rows.jsonl`,
and a folder without `fills.jsonl`, or with one cut short by a failed write, still draws the
fills it lacks.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| One file per holdout in a directory role | `tooling/run-folders` keeps a role to one regular file except `pytest` and `rehearsal`; one file whose lines name their holdout serves every reader, the reason of that ADR's candidates row | 2026-11-05 |
| Gzip on the store | The hand check needs plain `jq` and `shasum` | 2026-11-05 |
| Pickle or parquet | Neither is checkable by hand, and a pickle runs code on load | 2026-11-05 |
| Always re-draw every fill | A seeded synthesizer is fit twice, once in `score` and again in `rows`; the fill's bytes are already in hand when `score` draws it | 2026-12-14 |
| Privacy measures (MI, NNDR) as harness measures | They would move every recorded run's bytes | 2026-11-05 |
| One pass that scores the classifier-panel reading ([E7](../../EVIDENCE.md#e7-classifier-panel)) while regenerating | A panel failure would repeat the regeneration, and a failed reading would couple the stage-1 checks to stage 2 | 2026-11-05 |

## Enforcement

- Owner: `src/bko/evaluate/rows.py` (the command and the store's writer),
  `src/bko/evaluate/rows_read.py` (the store's reader), `src/bko/evaluate/fill_store.py` (the kept
  fills' writer and reader)
- Pinned by: `tests/test_evaluate_rows.py`, `tests/test_evaluate_fill_store.py`

## Reversal Conditions

**An E6 slice with no added held-out measure, rescored with `rows` at the commit its folder's
`versions` line names, reads `matches_folder=false` or exits 3 on the strict check 7**: the scoring
path moved, and the store waits until the rescore reproduces the folder again.

## Related

- [A run is read beside another on the test split neither copies](shared-test-split-reading.md)
- [Call-log replay](call-log-replay.md)
