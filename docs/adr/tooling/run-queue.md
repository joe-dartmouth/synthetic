---
status: accepted
topic: tooling
created: 2026-12-18
updated: 2026-12-18
---
# Run queue: a per-machine runner that takes registered run families through their stages

## Context

A registered run family is a chain of stages: `score` for each slice, `rows` and `panel` after it,
the merges, then the family's readings. Each stage is a documented `bko.evaluate` command with its
own inputs and outputs. A batch of families across this project's Macs and its CUDA machines needs
a plan written by hand, and a stage killed half way leaves files that a rerun must not mistake for
finished ones. Two commands refuse an existing output path and a log records the paths it was
given, so a stage cannot write to a temporary name and rename afterwards. `merge` refuses slices
whose `versions` lines differ, so a family stays on one machine and one commit.

## Decision Drivers

* **Must keep every output byte the same as the same command run by hand**: a job is the
  documented command, and nothing about the queue enters a CSV or a fill.
* **Must resume after a kill**: a finished stage is skipped, a stopped one is repeated, and no
  half-written output stands as a result.
* **Must keep a family on one machine and one commit.**
* **Must not spend money**: a paid run starts with `launch` alone.
* **Should keep the cores busy**: a job in a single-threaded stretch leaves cores idle.

## Decision

We will add a queue to `bko.evaluate`, run as `queue run` and `queue status`.

- **Graph.** Jobs come from `RUNS` by inverting `wholes_of` to find each whole run's slices: each
  slice's `score`, `rows` and `panel`, then the family's merge, panel merge and family readings
  (the score merge, the panel merge, `privacy`, `truth`, `representativeness` and
  `contradictions --rows`). The operator names each requested run's first folder id, as the
  register allocates ids; the queue allocates none. A request is a whole run, never a slice.
- **State.** Per-machine state lives under `runs/queue/<tag>/`; `runs/queue/` is not a run folder.
  A job is queued, running, complete, failed, skipped after a failed dependency, or refused.
- **One runner per tag.** The runner holds an `flock` on the tag's lock file and passes its
  descriptor to every job, so a live job of a dead runner still holds the lock and a second runner
  is refused until it exits. A lock held by live processes cannot go stale.
- **Jobs.** Each job is a documented command as an argument list, never through a shell, with its
  share of the machine's cores set as the runtime flags the command already takes.
- **Admission.** A job starts when its declared weight fits the free cores, or when the measured
  load shows room, with the jobs started in the last minutes counted at their declared weight
  because the load average has not caught up with them. A GPU job also needs a free GPU slot.
- **Output commit.** Each job runs in a stage directory and writes its outputs under a folder of
  its final name there. On success the runner records a completion marker, then moves the outputs
  into `runs/` with calls that refuse an existing target. A resume repeats a stage with no marker,
  finishes the moves of one with a marker, and refuses a target holding other bytes.
- **Refusals.** The queue refuses a paid run, a slice named as a request, a worktree at another
  commit than the tag's, a dirty tree, and a GPU job beyond `--gpus`.

## Rationale

The queue lives in `bko.evaluate` because its jobs are that package's commands and its graph is
that package's registry; nothing outside the package reads it. Inverting `wholes_of` keeps the
registry the one home of what a family is. The operator names each first folder id because the
register allocates ids, and an id taken from the folders present would reuse one the register
holds for a run that left no folder.

Staging outputs as folders makes the commit a rename of a folder or a link of a file, both of which
fail on an existing target. The marker precedes the moves so a crash between them is finished on
resume, not repeated.

Admission by declared weight alone leaves cores idle while a job is in a single-threaded stretch.
Admission by measured load alone admits too much: the one-minute load average shows about two
thirds of a new job's load a minute after it starts, so jobs started together would all pass.
Counting recent starts at their declared weight and capping the declared total fixes both.

## Consequences

**Gained**: a family runs to its end with one command per machine, resumes after a kill, and
writes the bytes the hand-run commands write.
**Accepted**: a family stays on one machine and commit; a job killed with SIGKILL can leave a
comparator's child process running, since those children run in their own sessions; two readings
the operator might want in a batch are not queued (those that take operator-chosen arguments).

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A networked queue | Each machine runs its own queue over its own clone; a family stays on one machine, so nothing needs to cross | 2026-12-18 |
| A Make or shell pipeline | No state to resume from, no dependency on a failed job's output, no admission by load | 2026-12-18 |
| A `mkstemp` file per output with a marker last | The stores refuse an existing path and a log records the paths it was given, so outputs are staged as folders and the marker precedes the moves | 2026-12-18 |
| `os.replace` for the moves | It overwrites silently; the moves use calls that refuse an existing target | 2026-12-18 |
| A pid-file lock | An `flock` held by live processes cannot go stale, so there is nothing stale to refuse | 2026-12-18 |
| Allocating folder ids from the folders present | It would reuse ids the register holds for runs that left no folder | 2026-12-18 |
| `ROLES` entries for queue state | Queue state is not a run's artifact, and `runs/queue/` is not a run folder | 2026-12-18 |
| Queueing paid runs | A paid run needs `launch`'s supervision, ceiling and resume protocol | 2026-12-18 |
| Readings that take operator-chosen arguments (`paired`, `means`, `compare`, `trace`, `syntheval`, `sdnist`) | Their arguments are the operator's choice, which a registered graph cannot hold | 2026-12-18 |
| Admission by declared weights alone | Cores idle while a job is in a single-threaded stretch | 2026-12-18 |
| Admission by measured load alone | The one-minute load average shows about two thirds of a new job's load a minute after it starts, so jobs started together would all pass | 2026-12-18 |

## Enforcement
- Owner: the `bko.evaluate` queue modules under src/bko/evaluate (queue, queue_jobs, queue_state, queue_runner)
- Pinned by: the queue's tests, tests/test_evaluate_queue_jobs.py and the tests/test_evaluate_queue_*.py files

## Reversal Conditions
A family's slices land with differing `versions` lines under the queue; a unit's acceptance names
moving jobs between machines; or a job admitted by measurement writes bytes that differ from the
same job run alone.

## Related
- [Run folders](run-folders.md)
- [Out-of-lock comparator arms](out-of-lock-comparator-arms.md)
- [Paid API request guard](paid-api-request-guard.md)
