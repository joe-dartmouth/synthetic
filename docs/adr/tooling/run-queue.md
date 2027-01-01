---
status: accepted
topic: tooling
created: 2026-12-18
updated: 2027-01-01
---
# Run queue: a per-machine runner that takes registered run families through their stages

## Context

A registered run family is a chain of stages: `score` for each slice, `rows` and `panel` after it,
the merges, then the family's readings. Each stage is a documented `bko.evaluate` command with its
own inputs and outputs. A batch of families across this project's Macs and its CUDA machines needs
a plan written by hand, and a stage killed half way leaves files that a rerun must not mistake for
finished ones. Two commands refuse an existing output path and a log records the paths it was
given, so a stage cannot write to a temporary name and rename afterwards. `merge` refuses slices
whose `data`, `experiment` or `versions` lines differ, but for the keys a slice sets for itself. The
`versions` line holds the commit, whether the tree is clean, the platform and the library versions,
and no machine's name. So a family must keep one commit and one platform with one set of versions;
two machines that write the same line can share it.

## Decision Drivers

* **Must keep every output byte the same as the same command run by hand**: a job is the
  documented command, and nothing about the queue enters a CSV or a fill.
* **Must resume after a kill**: a finished stage is skipped, a stopped one is repeated, and no
  half-written output stands as a result.
* **Must keep a family on one commit and one `versions` line**, which `merge` checks.
* **Must not spend money**: a paid run starts with `launch` alone.
* **Should keep the cores busy**: a job in a single-threaded stretch leaves cores idle.

## Decision

We will add a queue to `bko.evaluate`, run as `queue run` and `queue status`.

- **Graph.** Jobs come from `RUNS` by inverting `wholes_of` to find each whole run's slices: each
  slice's `score`, `rows` and `panel`, then the family's merge, panel merge and family readings
  (the score merge, the panel merge, `privacy`, `truth`, `representativeness` and
  `contradictions --rows`). The operator names each requested run's first folder id, as the
  register allocates ids; the queue allocates none. A request is a whole run, never a slice, so a
  tag's family runs on the tag's machine. A family split across machines runs outside the queue,
  each slice by hand or from a script at one commit, on machines whose `versions` lines are equal.
- **State.** Per-machine state lives under `runs/queue/<tag>/`, with what requeued jobs left in its
  `kept/`; `runs/queue/` is not a run folder.
  A job is queued, running, complete, failed, skipped after a failed or refused dependency, or
  refused, and its record says why in a `reason` where its exit code does not.
- **One runner per tag.** The runner holds an `flock` on the tag's lock file and passes its
  descriptor to every job, so a live job of a dead runner still holds the lock and a second runner
  is refused until it exits. A lock held by live processes cannot go stale.
- **Jobs.** Each job is a documented command as an argument list, never through a shell, with its
  share of the machine's cores set as the runtime flags the command already takes. It runs under
  the one-thread pin of `bko.core.child.THREADS` with only `PATH`, `HOME`, `TMPDIR`, `JAVA_HOME`
  and `PYTHONPATH` from the runner's environment, so the share is the flags alone and no
  credential reaches it.
- **Admission.** A job starts when its declared weight fits the free cores, or when the measured
  load shows room, with the jobs started in the last minutes counted at their declared weight
  because the load average has not caught up with them. A GPU job also needs a free GPU slot.
- **Output commit.** Each job runs in a stage directory and writes its outputs under a folder of its
  final name there. On success the runner records a completion marker, then moves the outputs into
  `runs/`: a whole folder by a rename onto a target it checks is absent first, each file of a
  reading by a link, which refuses an existing target. A resume repeats a stage with no marker,
  finishes the moves of one with a marker and intact files, and refuses a target holding another
  writer's bytes. The outputs and the folder they move into are synced to disk before the state says
  complete, and the job's record then holds each output's sha256.
- **Check on resume.** A resume reads each complete job's outputs against those sha256s, and each
  finished stage's files against its marker. A job with a missing or changed output is damaged, and
  so is a finished stage whose marker's bytes are lost. It
  runs again with every job that needs it, directly or through another, in the order of their needs.
  What each of them committed first moves under `kept/`: the whole folder for a job that commits a
  folder, its own files for a reading. A finished stage that is damaged, or whose job follows a
  damaged one, is discarded and its job requeued. A move into `kept/` is synced before the state is
  saved.
- **Kept logs.** Before a resume removes a requeued job's stage, the stage's standard error and
  every `.log` move to `kept/<job>-<n>/`, and the runner logs each file's sha256. A log that cannot
  be moved stops the resume.
- **Stop.** SIGTERM, SIGINT or SIGHUP sends SIGTERM to each running job's process group, then
  SIGKILL to every group after a grace, and a job's group is killed once its leader exits.
- **Refusals.** The queue refuses a paid run, a slice named as a request, a worktree at another
  commit than the tag's, a dirty tree, and a tag whose recorded requests, cores, GPU slots or data
  root differ. A GPU job beyond `--gpus`, and every job that would start after the checkout moves
  off the tag's commit or dirties, is marked `refused` and its dependants skipped.

## Rationale

The queue lives in `bko.evaluate` because its jobs are that package's commands and its graph is
that package's registry; nothing outside the package reads it. Inverting `wholes_of` keeps the
registry the one home of what a family is. The operator names each first folder id because the
register allocates ids, and an id taken from the folders present would reuse one the register
holds for a run that left no folder. One machine per family is how the queue meets the `versions`
rule without comparing machines, since its state and lock are one machine's. It is not `merge`'s
rule: `b4-cuts-empty` ran by slices on two machines at the user's request of 2026-12-26, and `merge`
took them
([B4](../../EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
Runs).

Staging outputs as folders makes the commit a rename of a folder or a link of a file. A link fails
on an existing target. A rename replaces an empty folder, so the runner checks the target is
absent first; an empty folder another writer makes between the check and the rename is replaced,
which a queue that owns its planned folders accepts. The marker precedes the moves so a crash
between them is finished on resume, not repeated.

A sync alone does not guard against a power loss, since `fsync` on macOS can leave bytes in the
drive's own cache. Reading the outputs on resume does, whatever lost them.

Admission by declared weight alone leaves cores idle while a job is in a single-threaded stretch.
Admission by measured load alone admits too much: the one-minute load average shows about two
thirds of a new job's load a minute after it starts, so jobs started together would all pass.
Counting recent starts at their declared weight and capping the declared total fixes both.

## Consequences

**Gained**: a family runs to its end with one command per machine, resumes after a kill, and writes
the bytes the hand-run commands write.
**Accepted**: a family under the queue stays on one machine and commit, so a split one gives up the
queue's resume, admission and family readings; a job killed with SIGKILL can leave a comparator's
child process running, since those children run in their own sessions; every resume hashes every
complete job's outputs; a job that follows a damaged one runs again without being hashed, so an
intact one is computed twice; a complete job whose record holds no sha256, as in a state file that
predates them, is trusted; a requeue clears the job's exit, signal and reason from the state, so the
operator keeps the runner's log; an orphan stage, which no record names, is removed with its logs;
the readings that take operator-chosen arguments are not queued (`paired`, `means`, `compare`,
`trace`, `syntheval`, `sdnist`, `shared`, `likelihood`, `accuracy`, `attribution` and `widening`).

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A networked queue | Each machine runs its own queue over its own clone; a queued family stays on one machine, so nothing needs to cross | 2026-12-18 |
| One machine as a rule for every family | `merge` checks the `versions` line, which two machines can share; the user asked to split `b4-cuts-empty` (Rationale) | 2026-12-26 |
| A Make or shell pipeline | No state to resume from, no dependency on a failed job's output, no admission by load | 2026-12-18 |
| A `mkstemp` file per output with a marker last | The stores refuse an existing path and a log records the paths it was given, so outputs are staged as folders and the marker precedes the moves | 2026-12-18 |
| `os.replace` for the moves | It overwrites a file silently; a file move is a link, which refuses an existing target, and the folder rename checks its target is absent first ([Rationale](#rationale)) | 2026-12-18 |
| A pid-file lock | An `flock` held by live processes cannot go stale, so there is nothing stale to refuse | 2026-12-18 |
| Allocating folder ids from the folders present | It would reuse ids the register holds for runs that left no folder | 2026-12-18 |
| `ROLES` entries for queue state | Queue state is not a run's artifact, and `runs/queue/` is not a run folder | 2026-12-18 |
| Queueing paid runs | A paid run needs `launch`'s supervision, ceiling and resume protocol | 2026-12-18 |
| Readings that take operator-chosen arguments (`paired`, `means`, `compare`, `trace`, `syntheval`, `sdnist`, `shared`, `likelihood`, `accuracy`, `attribution`, `widening`) | Their arguments (pairs, measures, holdouts, compared folders or families, candidates, scores or trace files) are the operator's choice, which a registered graph cannot hold | 2026-12-18 |
| Trusting a complete job's record on resume | A power loss can keep the state and lose the outputs: `b4-39-rows` ([B4](../../EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals), Runs) was held `complete` with a 0-byte `scores.csv` | 2027-01-01 |
| Leaving a complete job as it is when one it needs runs again | A job is admitted on its direct needs, so it could start while a folder further back that it reads is missing or being rebuilt | 2027-01-01 |
| Removing a requeued stage with its logs | The message that says why the command failed is in them | 2027-01-01 |
| Admission by declared weights alone | Cores idle while a job is in a single-threaded stretch | 2026-12-18 |
| Admission by measured load alone | The one-minute load average shows about two thirds of a new job's load a minute after it starts, so jobs started together would all pass | 2026-12-18 |

## Enforcement
- Owner: `src/bko/evaluate/queue.py`, `src/bko/evaluate/queue_jobs.py`,
  `src/bko/evaluate/queue_state.py`, `src/bko/evaluate/queue_runner.py`,
  `src/bko/evaluate/queue_admission.py`, `src/bko/evaluate/queue_kept.py`,
  `src/bko/evaluate/queue_stop.py`
- Pinned by: `tests/test_evaluate_queue_jobs.py`, `tests/test_evaluate_queue_admission.py`,
  `tests/test_evaluate_queue_guards.py`, `tests/test_evaluate_queue_kept.py`,
  `tests/test_evaluate_queue_resume.py`, `tests/test_evaluate_queue_runner.py`,
  `tests/test_evaluate_queue_stop.py`

## Reversal Conditions
A family's slices land with differing `versions` lines under the queue; a unit's acceptance names
moving jobs between machines; or a job admitted by measurement writes bytes that differ from the
same job run alone.

## Related
- [Run folders](run-folders.md)
- [Out-of-lock comparator arms](out-of-lock-comparator-arms.md)
- [Paid API request guard](paid-api-request-guard.md)
