---
status: accepted
topic: research
created: 2026-12-18
updated: 2027-01-01
---
# A panel reading copies an arm's rows from an earlier reading only when every input of the fit is equal

## Context

The comparator runs B4, B5 and B6 hold `none`, `real`, `bko-direct` and `bko-direct-2` on E23's
frames, holdouts, seeds and quota rule, so those arms' fills can equal E23's byte for byte, and
`panel` fits each of them again under every model. `bko-direct-2` is a coherent arm: where the frame
has a free field, its fill is byte-equal only on the platform that drew it
([B4](../../EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
Result, Platform). A reading that
fits the same inputs again spends its time on bytes it already holds. A reading that copies rows on a
weaker test than equality writes a CSV that differs from the one a full reading writes, and nothing
in the copied row shows it.

`privacy` rows are contrasts against a run family's reference arm, which is `real` for E12 and E13
and `bko-direct` for every comparator family, so two families' rows for one arm are not the same
quantity.

## Decision Drivers

* **Must write the bytes a full reading writes**, so a reused row is never a different number.
* **Must trace every copied row** to the reading it came from.
* **Must refuse a source it cannot verify** rather than copy from it.
* **Should cost one flag group**, with the source named by the operator.

## Decision

We will let `panel` **copy one arm's `AUGMENTED` rows for a holdout and model from one earlier
`panel` reading when every input of that fit is equal**, and fit the arm itself otherwise.

- **The inputs**: the arm's training rows (their digest recomputed at read time, the source's
  rebuilt from its store and split), the split line, the flagged cells' fingerprint (the source's
  read from the held-out row of its `scores.csv`), the experiment's removal, training fraction,
  synthetic share and cutoff and whether it writes ROC AUC, the model's settings, the thread pin,
  the Python, platform and library versions the `versions` line records, and a digest of the
  whole `bko` package's source. The frame's edges are not compared apart: the code digest pins
  the frame's definition and the store's binding pins its records.
- **The source** is a finished reading of a clean tree: its `versions` line reads `dirty=false`, so
  a tree whose state could not be read cannot serve either. Its store, its folder and its
  `scores.csv` hold the sha256s its own log records, its store binds to its folder with this
  reading's data digest, and the source is refused when any differs. These checks guard against
  accidental damage and a stale source, not against tampering: each sha256 is one the source's
  own log records, so someone who can write to the runs root can make a source pass.
- **Never copied**: the arms `prior-shift` and `class-weight`, whose fits read more than the
  training rows; a bench model; and any row when either run sets `decontaminate`.
- **The regression is always fitted** and compared with the source's rows. A difference refuses the
  source, because check 7 reads only the keys the scored folder holds, so the regression is the one
  model whose rows check the source's whole claim.
- **The trace**: each copied row is listed in `reused.csv` beside the CSV and logged with the
  source reading's folder and the key; each miss logs the first differing input. `reused.csv`
  follows the run folder's write rules: created once, mode 0600 and `O_EXCL`, after the last
  holdout passes every check, so a refused reading leaves none. `docs/DEVELOPMENT.md` holds the
  flags and the lines.

## Rationale

Equality of every input is the only test under which a copy is the row a fit would write: the fit is
deterministic given those inputs (ADR [`research/classifier-panel`](classifier-panel.md)). The digest
of the whole package is wider than the code a reading imports, so it can miss a reuse that would be
safe but can never copy a row a changed module would have written differently.

The source's training rows are rebuilt from its store and split, and the arm's are recomputed at read
time, so the test compares bytes and not the two logs' `arm` lines, which a damaged store would leave
unchanged. A model's rows are not found by splitting measure names, since a name can hold a hyphen
and a split would assign a row to the wrong model.

The source is named by three paths so that a reader sees which reading it copies from; the source's
log names its folder, which is resolved under `--runs-dir`, so a fourth path would add a way to be
wrong and no information.

## Consequences

**Gained**: a family whose arms equal an earlier family's skips those arms' fits; each copied row has
a source and a key in `reused.csv` and the log.

**Accepted**: a change to any file of the `bko` package, or to a library version, misses every
reuse, so a source read on another machine type serves only when its versions line matches; the
source must be a reading made at a clean commit, so a reading made on a dirty tree cannot serve; one
more file in the run folder.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Reusing `privacy` rows | They are contrasts against a family's reference arm, which differs between families | 2026-12-18 |
| A `--reuse-folder` flag | The source's log names its folder, resolved under `--runs-dir`, so one path fewer can be wrong | 2026-12-18 |
| A digest of the reading's import closure | A wider digest can only miss, never copy wrongly | 2026-12-18 |
| Trusting the two runs' `arm` lines without recomputing | A damaged store leaves a log line unchanged | 2026-12-18 |
| Finding a model's rows by splitting measure names | A measure name can hold a hyphen | 2026-12-18 |
| A shared fit cache on disk | It is a second store to verify | 2026-12-18 |

## Enforcement

- Owner: `src/bko/evaluate/reuse.py` (`Reuse`, `EXCLUDED`, `reading_line`),
  `src/bko/evaluate/reuse_source.py` (`opened`),
  `src/bko/evaluate/panel.py` (the flags and the `panel reading` line) and
  `src/bko/evaluate/run_scores.py` (each model asked before it is fitted, and the canary).
- Pinned by: `tests/test_evaluate_reuse.py` (equal inputs copy and the CSV equals a full reading,
  each input changed alone misses, the arms and models never copied, the canary, the trace),
  `tests/test_evaluate_reuse_source.py` (each source refusal) and
  `tests/test_evaluate_reuse_runs.py` (a source of another run, the runs root, the reused file
  written only after the last holdout passes)

## Reversal Conditions

Revisit this decision if a reused row differs from the recomputed row in any byte on any machine
type, or if a comparator slice's `panel` reading with `--reuse` saves under 10 % of the wall time
of the same reading without it.

## Related

- [A classifier panel reads recorded runs](classifier-panel.md)
- [Shared test split reading](shared-test-split-reading.md)
- [A recorded run's rows are rebuilt once](rebuilt-rows-store.md)
