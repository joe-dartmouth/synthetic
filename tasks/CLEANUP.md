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

## app

- **`cleanup:app/judged-criteria-arm-files-unnamed`: per-arm `compare` outputs carry no role.**
  Judged folders hold one `compare` table per candidate arm, named by the arm:

  ```
  $ ls runs/*-judged/criteria-*.csv | head -3
  runs/e10-3-judged/criteria-bko-direct-perturbed.csv
  runs/e10-3-judged/criteria-bko-direct-pram.csv
  runs/e10-31-judged/criteria-bko-direct-pram.csv
  ```

  and `ROLES` (`src/bko/app/runs.py`) names `criteria.csv` and `criteria.log` alone, so these
  files are artifacts that no role names, which is ADR `tooling/run-folders`' reversal
  condition. Deferred because the change that found it, the `paired` reading, writes no such
  file.

  **What discharges it:** a role, or a naming rule for per-arm `compare` outputs in `ROLES` and
  the Runs table of `docs/DEVELOPMENT.md`, with a test that such a file is named.

  **Trigger:** the next run that writes a per-arm `compare` output.

## datasets

- **`cleanup:datasets/agreement-sending-placeholder`: any non-blank `sending` text permits
  sending.** `permits_sending` (`src/bko/datasets/sources.py`) reads:

  ```
  return agreement is None or bool((agreement.sending or "").strip())
  ```

  so a placeholder such as `TBD` passes as a permission to send records to a third-party API.
  Deferred because the fix is code, outside the docs change that plans the direct set's dataset
  units, and no pinned `Source` carries an `Agreement` with `sending` text yet.

  **What discharges it:** `permits_sending` refuses a `sending` value that is not a recognisable
  permission (a placeholder included), with a test that a placeholder is refused.

  **Trigger:** the first dataset unit that pins a `Source` with an `Agreement`.

## docs

- **`cleanup:docs/e10-sleep-evidence-vacuous`: E10's Runs cites an empty sleep check.** E10's
  Runs in [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) says `pmset -g log` holds no `Sleep`, `Wake`
  or `DarkWake` event in its window. On the runner, `pmset -g log` records only `Assertions`,
  `Notification` and `Start` entries over its whole retention (read 2026-12-02), so a zero count
  shows nothing; E12's and E13's entries were qualified the same way. Deferred because the log's
  retention no longer covers E10's window, so the replacement evidence (its minute power samples
  and `caffeinate` assertions) has to be read from E10's own saved artifacts, if any survive.

  **What discharges it:** E10's sentence restated from evidence that covers its window, or
  qualified as unsupported where none survives.

  **Trigger:** the next change that edits E10's entry.

## evaluate

- **`cleanup:evaluate/shortfall-line-two-formats`: two log lines share the prefix `shortfall `
  with different keys.** `partial_fill` (`src/bko/evaluate/shortfall.py:63`) writes

  ```
  "shortfall holdout=%d arm=%s attempt=%d cell=%s short=%d quota=%d",
  ```

  and `give_up` (`src/bko/evaluate/waves.py:150`) writes

  ```
  "shortfall arm=%s seed=%d cell=%s short=%d quota=%d asked=%d limit=%d",
  ```

  so a reader that parses `shortfall` lines by prefix meets two key sets. Deferred because no
  reader under `src/bko/` parses a `shortfall` line today; `panel` reads a shortfall from the
  `arm` line's params. The `shortfall`-line tests of `tests/test_evaluate_partial_replica.py` and
  `tests/test_evaluate_partial_replica_readers.py` assert one format, the `partial_fill` key set,
  and do not discharge this entry.

  **What discharges it:** one of the two lines takes its own prefix, or a reader states which
  format it reads, with a test that a line of the other format is not misread.

  **Trigger:** the first reader that parses a `shortfall` line.

- **`cleanup:evaluate/e22-widening-confound`: E22's one `above` branch coincides with widened
  draws.** `codes-auto-local` minus hand on `bko-direct`'s removed-cell recall at 0.985 is
  `above`, +0.031924 [+0.012023, +0.051826]
  ([E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal), Read against).
  Its fills widened 5970 draws, 4.8% of the 125000 rows drawn, against 165 for the hand table's:
  per arm, draws widened to either label, to the nearest pattern, and fills with any, from

  ```
  $ awk '$5=="widened"{split($6,a,"=");split($10,e,"=");split($11,n,"=");E[a[2]]+=e[2];N[a[2]]+=n[2];W[a[2]]+=(e[2]+n[2]>0)}END{for(k in E)print k,E[k],N[k],W[k]}' runs/e22-{121..130}/scores.log
  bko-direct 2886 3084 100
  ```

  and the same over `runs/e22-{81..90}/scores.log`, `bko-direct 106 59 63`. So the contrast mixes
  the automatic table with the widened pool. Deferred because separating the two needs new compute or
  new code, outside the docs change that found it. The positivity in
  [RESEARCH.md](../docs/RESEARCH.md#support-deficiency)'s assumption (T) rules widening out, but
  that subsection is docs only and runs nothing, so only a unit that runs the widening can pay
  this.

  **What discharges it:** a widening-off control run of the `codes-auto-local` and `codes-hand`
  families at 0.985, or a reading that splits each fill's widened records from its unwidened ones,
  with E22's entry restated from it.

  **Trigger:** unit [`paper-scarcity`](paper-scarcity.md), whose mapping perturbation draws
  through the same widening.

- **`cleanup:evaluate/beside-boosting-contrast`: `compare --beside` reads the regression only,
  so no command reads the boosting model's contrast against another scores file.** ADR
  [`research/share-based-quota`](../docs/adr/research/share-based-quota.md) Decision 11 says
  "The boosting model's contrast is reported beside the regression's and decides nothing", and
  E21's Result reports it as not read: no `beside` line of `runs/e21-147/criteria.log` to
  `runs/e21-158/criteria.log` names a `-hgb` measure (`grep beside runs/e21-147/criteria.log |
  grep -c hgb` prints 0), though each merged `scores.csv` holds `recall-hgb` rows.
  `_log_beside` (`src/bko/evaluate/compare.py:229`) logs each series `pair` returns. Deferred
  because the contrast decides nothing under Decision 11 and E21's verdict stands without it.

  **What discharges it:** `compare --beside`, or another reading, logs the boosting model's
  `beside` contrasts, with a test, and E21's Result reports them; or Decision 11 drops the
  sentence in its own PR.

  **Trigger:** the next change to `compare`'s beside reading, or the next run read with
  `--beside` whose ADR reports the boosting model.

- **`cleanup:evaluate/trace-baseline-kept-fills`: `trace` names a baseline's method and seed
  instead of reading its records from a folder's `fills.jsonl`.** `rows` and `shared` answer each
  kept arm from the folder's `fills.jsonl` through `kept_runners`
  (`src/bko/evaluate/fill_store.py`). `trace` reaches a baseline through `trace_baseline`
  (`src/bko/evaluate/trace_lines.py`), one line naming its method and seed with no draw, so it
  fits nothing, and re-draws only `DIRECT_ARMS` fills, which `kept_arm` keeps out of
  `fills.jsonl`; it has nothing to read from the file until it traces a baseline's records.
  Deferred because no reading traces a baseline's records yet.

  **What discharges it:** `trace` reads a baseline's records from `fills.jsonl` when it comes to
  trace them, with a test that no baseline is fit; or the ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md) states why a
  baseline's line names its method and seed alone.

  **Trigger:** the next change to how `trace` reads a baseline fill.

- **`cleanup:evaluate/compare-refuses-blank-training`: `compare` and `accuracy` refuse a run
  with an arm whose training set was undefined at a holdout.** `criteria.py:178-181` raises
  `an interval needs 2 or more finite contrasts` when any contrast is not finite, so one blank
  holdout stops it however many finite contrasts remain, and `accuracy.py` raises on a NaN recall.
  A one-label training set scores blank and the run goes on, so either reading of such a run stops
  instead of reading it. Deferred because E18 reads through `paired`, which skips a pair with a
  non-finite value and so excludes the blank holdout (`paired.py:157-158`), and `means`, which
  counts it as blank.

  **What discharges it:** `compare` and `accuracy` exclude a blank holdout from the contrasts they
  read, as `paired` does, or their docs state the refusal, with a test.

  **Trigger:** the first run with an undefined training read by either.

- **`cleanup:evaluate/replayed-warning-dedupe`: `--parallel-attempts` dedupes a child attempt's
  replayed warnings per fill, not as a serial process does.** Attempt 1 runs in the parent
  (`src/bko/evaluate/parallel_attempts.py:14`, the call at `:298`), whose warnings reach the log
  through Python's warnings registry (`logging.captureWarnings`, `src/bko/core/logs.py:65`), and
  its `Outcome` carries no records. Each later attempt runs in a fresh spawned process, whose warning registries start
  empty, and the parent re-emits its captured `py.warnings` records through `replay`
  (`src/bko/evaluate/workers.py:126`), which drops a message only when it is in `warned`:

  ```
          if record.name == "py.warnings":
              if record.message in warned:
                  continue
              warned.add(record.message)
  ```

  `_decided` (`src/bko/evaluate/filling.py:176`) makes a new `warned` for each fill (`:187`,
  `warned: set[str] = set()`) and passes it to `replay` (`:190`), so the dedupe session is one
  arm's fill and its key is the formatted message. A serial run issues every attempt's warnings in
  one process. By the Python warnings module's own behavior, under the default filters each module
  keeps a registry keyed by text, category and line, which lasts across fills until it is cleared;
  a `warnings.catch_warnings` block clears every module's registry (`fit_memo.py`'s `replay`
  docstring). So the parallel log differs from a serial one in three ways:

  - Within a fill, a child replays a warning that attempt 1 already showed in the parent, since
    the parent's own warnings never enter `warned`.
  - Across fills, a warning a child replayed never enters the parent's registry, so the next
    fill's attempt 1 shows it again.
  - Across fills, a later fill's child replays a warning an earlier fill's child replayed, since
    each fill's `warned` starts empty.

  `scratchpad/replayed_warnings.py`, not committed, reproduces this on the real units with no
  run: in serial mode every attempt warns in one process configured by `bko.core.logs.configure`;
  in parallel mode attempt 1 warns in that process and each later attempt warns in a
  `workers.CONTEXT` child that runs `workers.child_setup` and sends `workers.captured()` back,
  which the parent replays through `workers.replay` with one `warned` set per fill, as
  `_decided` does. Every warning comes from one line, formatted as
  `<basename>:<line>: <Category>: <text>` and logged as `%(name)s: %(message)s`; `WW,WW` is two
  fills of two attempts that both warn, `-W,W-` two fills where only attempt 2, then attempt 1,
  warns:

  ```
  $ for fills in WW,WW -W,W-; do for mode in serial parallel; do echo "== $fills $mode"; uv run --no-sync python scratchpad/replayed_warnings.py $fills $mode </dev/null 2>&1; done; done
  == WW,WW serial
  repro: fill=1 attempt=1 warns=True in=parent
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=1 attempt=2 warns=True in=parent
  repro: fill=2 attempt=1 warns=True in=parent
  repro: fill=2 attempt=2 warns=True in=parent
  == WW,WW parallel
  repro: fill=1 attempt=1 warns=True in=parent
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=1 attempt=2 warns=True in=child
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=2 attempt=1 warns=True in=parent
  repro: fill=2 attempt=2 warns=True in=child
  py.warnings: replayed_warnings.py:32: UserWarning: W

  == -W,W- serial
  repro: fill=1 attempt=1 warns=False in=parent
  repro: fill=1 attempt=2 warns=True in=parent
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=2 attempt=1 warns=True in=parent
  repro: fill=2 attempt=2 warns=False in=parent
  == -W,W- parallel
  repro: fill=1 attempt=1 warns=False in=parent
  repro: fill=1 attempt=2 warns=True in=child
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=2 attempt=1 warns=True in=parent
  py.warnings: replayed_warnings.py:32: UserWarning: W

  repro: fill=2 attempt=2 warns=False in=child
  ```

  The serial runs log the warning once each; `WW,WW parallel` logs it three times (the
  within-fill and the child-to-child cases) and `-W,W- parallel` twice (the child-to-parent case).
  Not reproduced on a scored run. Deferred because it needs a design: where the dedupe registry
  lives across replays and the parent's own warnings, and what key it uses, such that the
  parallel log keeps the serial loop's lines. `test_kept_fill_and_lines_equal_sequential`
  (`tests/test_evaluate_parallel_attempts.py`) pins the log lines and the kept fill of one fill
  that issues no warnings; the dedupe itself is unit-tested by
  `test_a_repeated_warning_replays_once` (`tests/test_evaluate_workers.py:126-129`).

  **What discharges it:** a dedupe registry that spans what a serial process's registry spans,
  the parent's own warnings included, with the serial key, or ADR `research/e1-evaluation-protocol`
  stating the per-fill session and the parent's separate registry, with tests that a warning
  attempt 1 shows and a later attempt repeats within a fill, and a warning repeated across fills,
  log the same lines at a window of 1 and above.

  **Trigger:** the next change to `workers.replay` or to how `filling` replays child attempts.

  **Blocked on** a design for the registry's home across replays. Tracked in
  [the ADR](../docs/adr/research/e1-evaluation-protocol.md), whose parallel-attempts decision
  the design changes; that decision has no dedupe text yet, so the design must add it.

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

  `fit_log.held_awake` yields the `caffeinate` command it started, which `launch` writes to
  `launch.log` as `awake=` beside `power=`; a queue tag's log holds neither, so a run of record
  started through the queue has no line saying it ran on mains power and was held awake. The
  runner's exit code reaches no log either when the runner dies before its `queue done` line.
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

## generate

- **`cleanup:generate/logic-draw-refuses-sparse-cell`: `bko-logic`'s draw stops a run on a sparse
  cell.** On E13's Synthea removal, `bko-logic`'s gap fill on holdout 8 refused all five attempts
  and the run stopped (`runs/e13-1/scores.log`):

  ```
  2026-11-29 17:27:23,850-0500 WARNING bko.evaluate.run: retry holdout=8 arm=bko-logic attempt=4 reason=>=65/female/1 cannot draw stroke_disorder: no training record matches the draw
  2026-11-29 17:27:23,861-0500 ERROR bko.evaluate.run: refused holdout=8 arm=bko-logic attempts=5
  ```

  `_pick` (`src/bko/generate/donors.py`) finds no training record that matches the drawn
  `stroke_disorder` field and raises. Deferred because no registered E13 contrast reads `bko-logic`,
  and E13 was rerun without it as `e13-controls`.

  **What discharges it:** `bko-logic`'s forced pattern falls back, or refuses the attempt without
  stopping the run, with a test on a cell that holds no matching donor; or the arm is dropped from
  the confirmatory ablations.

  **Trigger:** unit [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md),
  which lists `bko-logic` as a confirmatory ablation.

## slm

- **`cleanup:slm/share-run-keeps-dropped-rows`: `bko.slm` trains on a synthetic-share run's
  dropped rows.** `read_holdout` (`src/bko/slm/__main__.py`) builds an arm's training set as

  ```
  training = pd.concat([split.train, added])
  ```

  and under a synthetic share `ready.ablated.train` is the whole training split, the dropped rows
  included (`Prepared.dropped`). So an E18 fill is added beside the rows it replaces, and at
  share 1 the adapter trains on twice the split's rows, where `bko.evaluate` trains each
  classifier on the split less the dropped rows plus the fill. Deferred because the change that
  added the share made no `bko.slm` edit, and no LoRA run reads an E18 folder yet.

  **What discharges it:** `read_holdout` refuses a run with a synthetic share, or trains on the
  split less `Prepared.dropped` plus the fill, with a test on a share run's holdout.

  **Trigger:** unit `slm-lora-results`, or the first change that points `bko.slm` at a share run.

  **Blocked on** the LoRA unit, which owns `bko.slm`'s training sets. Tracked in
  [`slm-lora-results`](slm-lora-results.md).

## tests

- **`cleanup:tests/pinned-pattern-spy-annotation`: the pinned pattern spy names the wrong
  argument type.** `counted` and `tally` in `tests/test_generate_direct.py`
  (`test_a_cells_pattern_filter_runs_once_per_group_and_drawn_pattern`) annotate a predicate of
  `Mapping[str, float]`:

  ```
  def counted(*args: Any) -> Callable[[Mapping[str, float]], bool]:
      ...
      def tally(record: Mapping[str, float]) -> bool:
  ```

  while `bko.generate.patterns.pattern`, called with `shown` as `matching` and `widen` call it,
  returns a predicate of a `_Source`. Deferred because the file is pinned by ADR
  `research/bkb-direct-generation`, and the pattern-cache change kept every pinned file
  unchanged.

  **What discharges it:** `counted` returns `Callable[[_Source], bool]` and `tally` takes a
  `_Source`.

  **Trigger:** the next change to `tests/test_generate_direct.py`.

  **Blocked on** a change allowed to edit a file the ADR pins. Tracked in
  [the ADR](../docs/adr/research/bkb-direct-generation.md).

- **`cleanup:tests/evidence-figures-unguarded`: no check reads an EVIDENCE figure against its run
  folder.** A Result figure or a Runs sha256 in [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) is
  checked by no test: `runs/` is gitignored, so the gate cannot read it. With E13's flagged Brier
  contrast rewritten as `+0.027046 [-0.038030, +0.016062]`, a sign and a bound flipped, every test
  file under `tests/` that names `EVIDENCE` still passes. Deferred because
  the gate reads no `runs/` folder by design, and the opt-in check this needs is its own change.

  **What discharges it:** an opt-in check in the style of `--releases` that re-runs each figure's
  quoted command against its run folder and compares the output with the text, and each sha256
  with `shasum -a 256` of the file it names.

  **Trigger:** the next change to the results-recording workflow.

- **`cleanup:tests/unit-adrs-existing-adr-unchecked`: the task-unit test checks an `adrs` id's
  topic directory only.** `tests/test_task_units.py:179-188` refuses an id whose topic names no
  directory under `docs/adr/`, and accepts an id whose file does not exist. Deferred because no
  unit names a missing ADR yet.

  **What discharges it:** the test refuses an `adrs` id whose file does not exist.

  **Trigger:** the next change to that test.
