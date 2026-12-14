---
status: accepted
topic: research
created: 2026-12-05
updated: 2026-12-14
---
# A frame names two ordered cell axes: a banded or coded first axis, a coded second axis, then the label

## Context

The 2-pager's gap rule counts training records per age-sex subgroup-label combination
(`docs/RESEARCH.md` section 2), and every frame loaded so far describes a person, so its cell is an
age band, a sex and the label, and only the band edges vary between frames (ADR
[`research/uci-evaluation-frame`](uci-evaluation-frame.md)). The cell helpers, the quota counts,
the gap listings, the removed-cell rule and `bko-direct`'s fill read that cell.

ADR [`research/non-health-dataset-selection`](non-health-dataset-selection.md) chooses two
exploratory non-health frames, NVD CVE records with the KEV label and the VERIS Community
Database. Neither record describes a person, so neither has an age or a sex to band and code, and
each needs two coded axes of its own. The cell machinery has to read such a frame's axes before
either frame loads, without moving a byte of what the person frames write.

Axis names reach disk in two places only: the gap listing's CSV header and the Synthea ablation
log. Every identity-checked file (the call log, the candidates files, `scores.csv`, the `rows`
store) holds cell values, never axis names.

## Decision Drivers

* **Must leave every person frame's bytes unchanged**: `DRAW_DIGEST`, `ADDED_DIGEST`, the gap
  listings, and the stores and scores the identity checks re-read.
* **Must let a frame whose record is not a person list its training split's gaps** under the
  20-record rule.
* **Must give the type checker one spelling to follow to every call site**, so no caller holding
  another frame falls back to age band by sex.
* **Must keep every reader that names `age` and `sex` from reading another frame's records.**

## Decision

1. **Two ordered axes.** A frame names a first axis and a second axis
   (`bko.datasets.cells.CellAxes`). The first axis is banded (`BandedAxis`: a numeric field and
   strictly increasing edges, labelled `<a`, `a-(b-1)`, `>=z`) or coded (`CodedAxis`). The second
   axis is coded: it is set on every added row, and the drop rule checks it. `CellAxes` refuses a
   second axis that is not coded, `BandedAxis` refuses edges that are empty or do not increase,
   `CodedAxis` refuses empty codes, and a frame refuses two axes that read one field.
2. **The cell key.** A cell key is `(first label, second label, label)`, the label last, binary
   and named `target`.
3. **Grid order.** The grid runs over the first axis in its declared order, then the second axis
   in codebook order, then the label, 0 before 1.
4. **Coded labels.** A coded axis's labels are its codebook meanings, each non-empty, unique, and
   free of `/`, `,` and whitespace, since a key is joined with `/` and written into `key=value`
   log lines. A frame gives such an axis one-token meanings.
5. **The person frame.** A frame with `axes=None` is a person frame: age band by sex over its
   `edges`, the axes `person_axes(edges)` returns. `FrameSpec.cell_axes` resolves either case.
6. **One keyword.** The cell helpers take `axes: CellAxes` in place of `edges`. A caller holding a
   frame passes `axes=frame.cell_axes`; a reader that only ever reads a person frame keeps its own
   `edges` parameter and passes `axes=person_axes(edges)`.
7. **The readers.** Cells, quotas, gap listings, the removed-cell rule and `bko-direct`'s fill
   read the frame's axes. `bko.gaps.quota.expected_size` reads the second axis by position, over
   every other value of it.
8. **Names on disk.** Axis names reach disk only in the gap listing's header and the Synthea
   ablation log. A person frame's names are `age_band` and `sex`.
9. **Scoring and `bko-kb` stay person-only.** `score_holdout`, which `score`, `rows`, `panel` and
   `shared` score each holdout through, refuses a frame that names its own axes, with a
   `ContractError` naming the frame's two axis names, before any arm runs; `run` refuses it too,
   before it checks the experiment's cells. The Messages prompt, its reply schema, the rehearsal
   parser and the name-keyed baselines are reached only through `score_holdout`, so they stay
   person-only. `bko-kb` (`bko.generate.direct.sample` at `donors=False`,
   `bko.generate.knowledge_draw.kb_sample`) refuses such a frame with the same error.

## Rationale

A banded or coded first axis covers both kinds of frame: a person frame's age is numeric and is
banded at the frame's edges, and a non-health frame's first axis is a named code. The second axis
is coded because it is copied onto every added row from the cell and the drop rule keeps only rows
on their cell, which needs a finite set of values to compare. Two axes keep the grid the 2-pager's
shape, and each axis is a dataset's own category rather than a cutoff the frame chooses (ADR
[`research/non-health-dataset-selection`](non-health-dataset-selection.md), Rationale).

Keeping the label last, binary and named `target` leaves every reader of the label untouched. The
grid order restates the person frames' order (age band youngest first, `female` before `male`, 0
before 1), so a person frame's listing and counts are unchanged.

A coded label is written inside a cell key joined with `/`, and the key into `key=value` log
lines, so a `/`, a `,` or whitespace in a label would make a key or a line read two ways. Refusing
such a label when the axis is built keeps every key readable.

`axes=None` as the person default means no existing frame names its axes, so every existing
frame's bytes come from the same age band by sex as before, and the digests and the stored runs
are the check.

`expected_size` already reads its neighbours over every other value of the second axis by
position, so it reads a non-health frame's second axis as it reads sex.

The Messages prompt states age and sex by name, its reply schema and the rehearsal parser read
them by name, and the bootstrap baseline and the utility helper read `age` and `sex` columns by
name (`src/bko/baselines/bootstrap.py`, `src/bko/evaluate/utility.py`). Each is reached only
through `score_holdout`. One refusal at its entry keeps all of them from silently misreading a
frame with its own axes, whichever command scores the holdout, and NVD's and VCDB's frames list
gaps and score no arm. `bko-kb` reads the age range's two ends and draws `age` and `sex` by name, so
it refuses such a frame at its own entry.

The acceptance reruns read existing run folders under the axes and compare the output with the
stored file:

    mkdir runs/<out>-rows && env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python -m bko.evaluate rows e10-pilot-thin --folder runs/e10-3 --rows runs/<out>-rows/rows.jsonl > runs/<out>-rows/scores.csv 2> runs/<out>-rows/scores.log </dev/null
    cmp runs/<out>-rows/rows.jsonl runs/e10-3-rows/rows.jsonl
    mkdir runs/<out>-replay && uv run --no-sync python -m bko.evaluate score e1 --replay runs/e1-5/calls.jsonl --log runs/<out>-replay/calls.jsonl --candidates runs/<out>-replay/holdout-candidates.jsonl > runs/<out>-replay/scores.csv 2> runs/<out>-replay/scores.log </dev/null
    cmp runs/<out>-replay/scores.csv runs/e1-5/scores.csv

The gap listings of the UCI and ACS training splits are compared the same way, against the same
commands run at the source before the axes:

    uv run --no-sync python -m bko.gaps uci > <out>/gaps-uci.csv
    uv run --no-sync python -m bko.gaps acs > <out>/gaps-acs.csv

Measured 2026-12-05 at commit `153fe8a`, against the same four commands at `23115c4`, the source
before the axes: every `cmp` exits 0. The stored files are reproduced at both commits.

| Output | sha256 |
|---|---|
| `rows.jsonl` (equals `runs/e10-3-rows/rows.jsonl`) | `01a3fff52732facc42ec4e34eec38fdcbb7afbcf293384fd0f3844bf353ff7c4` |
| replay `scores.csv` (equals `runs/e1-5/scores.csv`) | `eb93a3f8576135ae48fa541e7a4f2edb60348aad2b5e128092b4caf0b70b1887` |
| `gaps-uci.csv` | `4ade56cc61e05bfb2e77a67c78bbbd94db3d1e21f0d6ee4a74b78913f13840e2` |
| `gaps-acs.csv` | `530bd629acc8870dbfb18fc5692ba927ce66a2edb5ca9f03889688150e03dbfd` |

## Consequences

* A non-health frame lists its training split's gaps through the same helpers, quotas and
  listings as a person frame.
* A person frame's gap listing keeps its `age_band,sex,target` header, and every stored run and
  digest re-reads unchanged.
* A frame that names its own axes cannot be scored: `score_holdout`, so `score`, `rows`, `panel`
  and `shared`, and `bko-kb` refuse it with a `ContractError`. NVD's and VCDB's frames list gaps
  and score no arm.
* A coded axis's codebook meanings are one token each; a longer wording goes in the frame's column
  descriptions.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Fixed age band by sex on every frame | A frame whose record is not a person has no age or sex, so it could list no gap | 2026-12-04 |
| A `cell_columns` tuple of bare names on the frame | A bare name gives no band rule for a numeric axis, so a numeric first axis would read every value as its own cell | 2026-12-04 |
| An axes object passed under the name `edges` | The name would say band edges while holding axes, so a reader and the type checker would follow the wrong meaning | 2026-12-04 |
| A second keyword beside `edges` | Two keywords on every cell helper's signature leave a caller free to pass the wrong one, and the type checker cannot tell which wins | 2026-12-04 |
| A third axis | The 2-pager's grid has two axes, and a third multiplies the cells the 20-record rule must fill | 2026-12-04 |

## Enforcement

- Owner: `src/bko/datasets/cells.py`, `src/bko/datasets/frames.py`
- Pinned by: `tests/test_datasets_cells.py`, `tests/test_datasets_frame.py`,
  `tests/test_gaps_quota.py`, `tests/test_generate_direct.py`, `tests/test_evaluate_direct.py`,
  `tests/test_generate_knowledge_draw.py`, `tests/test_evaluate_frame.py`

## Reversal Conditions

**Both non-health frames, NVD's and VCDB's, are excluded under the 5,000-record rule** of ADR
[`research/non-health-dataset-selection`](non-health-dataset-selection.md); then no frame names
its own axes, and the mechanism is removed. The check is each frame unit's ADR, which records the
training split's record count.

## Related

- [The UCI evaluation frame: Cleveland records, a binary label and a cell-stratified split](uci-evaluation-frame.md)
- [Non-health frames are chosen by a four-condition rule, with terms quoted from the primary page: NVD with KEV over CWE, and VCDB](non-health-dataset-selection.md)
- [Direct generation draws each mapped concept at its fused share and reads fields from matching records](bkb-direct-generation.md)
- [A flagged cell's quota can be read from its fused shares and its neighbours' label split, beside the fixed fill](share-based-quota.md)
