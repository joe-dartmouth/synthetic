---
status: accepted
topic: tooling
created: 2026-12-18
updated: 2026-12-20
---
# Check EVIDENCE's cited sha256 under an opt-in flag

## Context

`docs/EVIDENCE.md` cites each run's artifacts by name and sha256 in its entries' Runs cells. The
gate reads none of them: `runs/` is gitignored and holds only the runs of the machine that ran
them. So a file overwritten after its row was written, or a row whose digest was copied wrong,
stays unnoticed until a reader recomputes it by hand.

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
   `READERS` (`paired`), called in process with the argument list that file holds. A `runs/` path
   in it must resolve under the repository's `runs/`, and a missing run folder fails the check
   before the reader runs; so does a reading that derives no rows. The figure,
   `mean [low, high]`, is compared at 6 decimals at its anchor and position in the entry's Result
   cell: a registered Result sentence has one anchor phrase, which occurs once in the cell, and
   its figures follow it in the reading's row order, before the next registered anchor. The
   file's list is the coverage; a figure outside it is not checked.

## Rationale

Cell-level attribution needs no reading of the row's prose. A cell names its runs as ids, ranges
and braces, and a file name in one folder of them holds the cited bytes or the row is wrong. A
digest is 256 bits, so a match in any candidate folder of the cell is the cited file. Reading a
`scratchpad/` path through its linked folder keeps the check inside `runs/`, and the linked file is
the same file as the row's path.

## Consequences

**Gained**: one command proves the register's cited files on the machine that holds them.
**Accepted**: a label token is not checked, and a run copied to another machine is checked there
only once its folder is in that machine's `runs/`. The run reads every cited file whole.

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
- Pinned by: `tests/test_evidence_citations.py`
- Also pinned by: `tests/test_evidence_figure_rules.py` (Decision 7)
- Also `tests/test_skip_policy.py` (the `--evidence` opt-in that `tests/conftest.py` holds).

## Reversal Conditions

**A register kept in machine-readable form retires the parser.** If each run's artifacts and
digests move to a structured file beside the register, the check reads that file instead.

## Related

- [Run folders](run-folders.md)
- [Prose describes guards](prose-describes-guards-never-licenses-changes.md)
