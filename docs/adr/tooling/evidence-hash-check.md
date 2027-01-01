---
status: accepted
topic: tooling
created: 2026-12-18
updated: 2027-01-01
---
# Check EVIDENCE's cited sha256 and listed Result figures under an opt-in flag

## Context

`docs/EVIDENCE.md` cites each run's artifacts by name and sha256 in its entries' Runs cells. The
gate reads none of them: `runs/` is gitignored and holds only the runs of the machine that ran
them. So a file overwritten after its row was written, or a row whose digest was copied wrong,
stays unnoticed until a reader recomputes it by hand. The same holds for an entry's Result cell:
its figures are read from those files, and a sign or bound typed wrong there is read by no test.

## Decision Drivers

* **Must prove every file a Runs cell cites still holds its cited bytes**, on the machine that
  holds the runs.
* **Must keep the gate free of `runs/`**, which other machines lack.
* **Must run no text of the register**: its quoted commands hold placeholders and redirects.
* **Must prove a Result figure still equals what its run folder derives.**

## Decision

1. The check is opt-in, under the `evidence` marker and the `--evidence` flag, as paid and
   release tests are.
2. A citation is a backticked name followed by a backticked 64-hex digest inside an entry's
   Runs cell, bare or after `sha256 ` or `(sha256 `. A digest outside a Runs cell is not read. The cell runs from the row's first column bar to its last, so an escaped `\|` in a
   quoted command does not end it.
3. A citation is attributed at the cell. Its candidates are the files of its name in the folder of
   every run id the cell names (single ids, ids in `runs/` paths, `` `x-1` to `x-9` `` ranges and
   `runs/x-{1..9}` braces), in each id's `-<suffix>` siblings and in each one's `rehearsal/`. A
   name holding `/` is read under `runs/`. A row that names `scratchpad/` keeps its artifacts where
   it says (`docs/DEVELOPMENT.md`, Runs), so a file name is also read in each `scratchpad/`
   directory the cell names a file in, and a `scratchpad/` path where it says and through its base
   name in the run folders, which hold the latest run's hard-linked copy; a base name matches less
   narrowly than a path.
4. A citation whose name is a file name (a base and an extension, with no glob character) or
   holds `/` must match one candidate's sha256, or the test fails and lists it with the run ids
   and each candidate's digest. Any other token, such as `replay`, `-cllm` or `criteria-*.csv`,
   is a label and is not checked, and so is a name holding a placeholder or glob character, such
   as `runs/g3-<n>/criteria.csv`.
5. A candidate whose real path, links followed, leaves `runs/`, or `scratchpad/` for a scratch
   candidate, is left out.
6. No command quoted in `docs/EVIDENCE.md` is run. A Result figure is checked under Decision 7,
   not by its citation.
7. Each Result figure listed in `tests/test_evidence_figures.py` is re-derived by a reader in
   `READERS` (`paired`), called in process with the argument list that file holds. A reading's
   argument that holds `/` must be a `runs/` path, and it must resolve under the repository's
   `runs/`; a missing run folder fails the check before the reader runs. A non-zero exit, an
   exception of the reader, a CSV that cannot be read and a reading that derives no rows each
   fail it too. A listed reading must give one row per arm, against and measure, so one scope and
   one source. The figure, `mean [low, high]`, is compared at 6 decimals at its anchor and
   position in the entry's Result cell: a registered Result sentence has one anchor phrase, which
   occurs once in the cell, and its figures follow it in the group's listed row order. Between
   two listed anchors of an entry a lost figure fails as a shortfall; after the entry's last
   listed anchor the search runs to the end of the cell. A blank or NaN derived value reads as
   `undefined`, which never equals a printed figure. A Holm-adjusted p printed right after a
   listed figure, as `` (`p_holm=0.0335808`) ``, is compared with the derived `p_holm` at `%.6g`,
   the format `paired` logs, as text; a blank or NaN derived p never equals it. A listed figure
   that prints none passes without one, unless its group states how many of its figures print a p,
   when another count fails. A `p_holm` value printed any other way, from the anchor to the figure
   after the last listed one or to the group's end, fails the check, since nothing ties it to its
   contrast. Such a value is `p_holm`, then any backticks, asterisks and spaces, then at most one
   of `=`, `:`, `≈`, `is`, `of` and `equals`, then a number or `nan`, in backticks or not. Not
   caught, for example: a bound written with `<`, `>` or a word such as `above`, a number after a
   comma or an opening parenthesis, and a p not spelled `p_holm`. The file's list is the coverage: a
   figure outside it, and a printed figure after a group's listed rows, are not checked.

## Rationale

Cell-level attribution needs no reading of the row's prose. A cell names its runs as ids, ranges
and braces, and a file name in one folder of them holds the cited bytes or the row is wrong. A
digest is 256 bits, so a match in any candidate folder of the cell is the cited file. Reading a
`scratchpad/` path through its linked folder keeps the check inside `runs/`, and the linked file is
the same file as the row's path.

A Result figure is a reading's output, not a file's bytes, so its check re-derives it. Calling the
reader in process with an argument list held in a test file runs no register text, and an anchor
phrase that occurs once fixes which printed copy a figure is, where a search for the figure's text
would pass while a duplicate copy holds the edit.

## Consequences

**Gained**: one command proves the register's cited files on the machine that holds them.
**Gained**: the same flag proves each listed Result figure against what its run folder derives.
**Accepted**: a label token is not checked, and a run copied to another machine is checked there
only once its folder is in that machine's `runs/`. The run reads every cited file whole. Only the
figures `tests/test_evidence_figures.py` lists are checked, no check reads the arm or the verdict
words beside a figure (`cleanup:tests/figure-check-does-not-bind-labels`), and its argument lists
are copied by hand from the Runs rows, so a row edited without its list drifts from what the check
runs.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Re-running each figure's quoted command parsed from the markdown | Runs docs text as shell; the commands hold placeholders, brace expansions and redirects | 2026-12-18 |
| Attributing each citation to one folder from the row's prose | The prose gives id ranges; cell-level attribution verifies every file citation without it | 2026-12-18 |
| Checking only names in `ROLES` and `PER_ARM` | Leaves cited non-role files unchecked, and a mistyped role name reads as a label | 2026-12-18 |
| Finding a figure by substring search in the register | A figure printed twice hides an edit to one copy | 2026-12-20 |
| Reading a figure from the stored `paired.csv` | The hash check already proves those bytes; re-deriving proves the figure follows from the scores | 2026-12-20 |
| Running a reader as a subprocess or through a shell | In-process calls with a fixed argument list run no shell text and need no environment | 2026-12-20 |

## Enforcement

- Owner: `tests/_evidence.py`, and `tests/_evidence_figures.py` for Decision 7
- Pinned by: `tests/test_evidence_citations.py`, `tests/test_evidence_figure_rules.py` (Decision 7)
- Also `tests/test_skip_policy.py` (the `--evidence` opt-in that `tests/conftest.py` holds).

## Reversal Conditions

**A register kept in machine-readable form retires the parser.** If each run's artifacts and
digests move to a structured file beside the register, the check reads that file instead. If
each Result figure is generated into the register from its reading rather than typed, the figure
check and its hand-copied argument lists retire.

## Related

- [Run folders](run-folders.md)
- [Prose describes guards](prose-describes-guards-never-licenses-changes.md)
