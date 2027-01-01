# Cleanup backlog

Small owed work that no task unit carries: review findings judged outside the boundary of the
change that found them, costs that do not bite at today's sizes, and gaps a later reader will trip
over. Each entry names its blocker when it has one.

The research queue lives elsewhere: planned work is a task unit on a set's index
([`experiments-index.md`](experiments-index.md) or [`direct-index.md`](direct-index.md)), and
unscheduled research is in
[`docs/IDEAS.md`](../docs/IDEAS.md). An entry here is not on any plan. It waits for a change that
passes close enough to pay it.

## The contract

- **A review that defers a finding files it here.** A finding fixed in its own diff needs no
  record. One judged out of boundary gets an entry, or it is lost.
- **Read this file before scoping a change.** Pay any entry in the surface you are about to touch.
- **Keys are `cleanup:<topic>/<slug>`.** The topic is the surface whose code must change, not the
  place the symptom shows: a stage under `src/bko/` (`ontology`, `datasets`, ...) or one of `docs`,
  `tests`, `tools`, `tasks`. The slug says what is wrong. Cite an entry by its key in a code span.
  Two filings of one finding write the same key and collide, which is the point. A key is never
  reused.
- **An entry carries its evidence**: a reproduction, a measurement, or the quoted output that
  shows the problem. It also says why it was deferred, what discharges it, and its trigger: the
  change that should pay it.
- **`Blocked on` marks an entry that cannot be paid yet.** It names the missing thing and links to
  where the unblocking work is tracked. A blocked entry is still owed; it is not a softer deletion.
- **An entry leaves when it stops describing owed work, and is deleted, not archived.** Git is the
  history; this file is the queue. Delete it in the commit that pays it, or in a commit that says
  why it no longer holds (it did not reproduce, its subject was removed, or another document now
  owns the work and states the argument itself). An entry paid in part stays, narrowed to what is
  still owed. Deleting an entry also deletes every citation of its key.
- **One heading per topic**, and a heading goes with its last entry.
- **No counts.** Derive them from the file when you need them.

`tests/test_cleanup_backlog.py` enforces the key form, the topic set, unique keys, that every cited
key resolves, that each entry names what discharges it and its trigger, and that a blocked entry
links to where its blocker is tracked.

## evaluate

- **`cleanup:evaluate/queue-complete-outlives-lost-outputs`: after a power loss the run queue can
  hold a stage `complete` whose outputs are lost.** In `src/bko/evaluate/queue_state.py`,
  `mark_complete` hashes a stage's outputs without syncing them to disk, then syncs its own marker,
  and `commit` renames or links the outputs into `runs/` without syncing the folder. The state file
  is synced, so `complete` can survive a power loss that the outputs do not, and a resume trusts it.
  This is a reviewer's reading of the code; it was not reproduced. What was seen is `b4-39-rows`
  ([B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
  Runs): the machine lost power at 2026-12-28T22:27Z, and the folder holds a 0-byte `scores.csv` and
  a `scores.log` ending in 1369 NUL bytes, while the queue holds the stage `complete`, exit 0, and
  did not run it again.
  Deferred because it is a `src` change with tests, outside the results PR that found it. Nothing
  blocks it.
  **What discharges it:** each output and the folder it moves into are synced before the state says
  `complete`, or a resume checks a complete stage's files against the marker's sha256 and repeats a
  stage that fails; a test shows that a truncated output is not taken as complete.
  **Trigger:** the next change to `src/bko/evaluate/queue_state.py`, or the next queue run on a
  machine that can lose power.

## tests

- **`cleanup:tests/figure-check-does-not-bind-labels`: the evidence figures check does not bind a
  figure to its printed arm label or verdict words.** `tests/_evidence_figures.py` matches the
  figures after an anchor to the group's listed rows by position and reads no other words, so a
  Result sentence that names the wrong arm beside a figure, or calls an interval wholly above 0
  that includes it, passes `tests/test_evidence_figures.py --evidence` (read from the code).
  Deferred because it needs a design for reading the arm and verdict words beside a figure, whose
  wording differs between entries.
  **What discharges it:** the check derives, for each listed figure, the arm it is printed against
  and any verdict word beside it, and a test shows that a swapped label and a wrong verdict fail.
  **Trigger:** the next change to `tests/_evidence_figures.py` or to how a Result sentence prints a
  contrast.
- **`cleanup:tests/figure-check-reads-paired-only`: the evidence figures check re-derives `paired`
  readings alone.** `READERS` in `tests/_evidence_figures.py` holds `paired` and no other, so in the
  Results of
  [B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals)
  and
  [B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals) the
  `privacy` contrasts, B4's rows of `means`, and the short-fill, fit-time and platform counts are
  not registered, and a wrong one passes. A review matched the contrasts and the means to their
  logs by hand, so they are right as recorded.
  Deferred because a second reader is a new abstraction in the checker, and ADR
  [`tooling/evidence-hash-check`](../docs/adr/tooling/evidence-hash-check.md), Decision 7, says an
  unlisted figure is not checked. Nothing blocks it.
  **What discharges it:** the check reads `privacy` and `means` outputs as well, B4's and B6's
  figures of both are registered, and a test shows that a wrong one fails.
  **Trigger:** the next entry whose Result prints a `privacy` or `means` figure, or the next change
  to `READERS`.
