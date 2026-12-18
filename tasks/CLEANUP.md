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

- **`cleanup:evaluate/queue-run-evidence-unlogged`: `queue run` logs neither its power reading
  nor its keep-awake, and its docs name no way to start it detached.** `run`
  (`src/bko/evaluate/queue_runner.py`) reads the power once and logs it only when it could not be
  read, then holds the machine awake and drops what holds it:

  ```
      if battery is None:
          logger.info("queue power=unchecked")
  ```

  ```
          with machine.awake():
              return runner.loop()
  ```

  `fit_log.held_awake` yields what holds the machine, the `caffeinate` command on macOS, and
  `launch` writes `power=` and `awake=` lines to `launch.log`; a queue tag's log holds neither,
  so a run of record started through the queue has no line saying it ran on mains power and was
  held awake. The runner's exit code reaches no log either when the runner dies before its
  `queue done` line.
  `queue_stop.stopping` installs a handler for each of `stopping.SIGNALS`, SIGHUP among them, in
  place of the one it finds, so a runner started under `nohup` still stops when its terminal
  closes, and the queue paragraph of [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation)
  says nothing on keep-awake or on starting the runner in its own session. Deferred because it
  is queue code outside the entries the change that found it pays.

  **What discharges it:** `queue run` logs `power=` and `awake=` lines as `launch` does, with a
  test, and the queue paragraph says what holds the machine awake and names a detached session,
  such as `screen -dmS`, as the way to start a long tag.

  **Trigger:** before the next `queue run` of record, which
  [`evaluate-composite-dev-results`](evaluate-composite-dev-results.md) or
  [`evaluate-share-one-results`](evaluate-share-one-results.md) starts.
