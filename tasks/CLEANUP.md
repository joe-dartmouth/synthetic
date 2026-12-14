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

- **`cleanup:docs/e22-auto-local-full-removal-inferred`: E22 reads no mapping effect for
  `auto-local` at full removal on E6's frame without tracing it.** E22's Read against in
  [`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)
  says "`auto-local`'s rows on E6's frame each name one field's state, so by the same construction
  its 1.0 contrasts, against hand and against `bko-nomap`, read none either; that is an inference
  from the table, not a traced draw". Unlike `auto-lexical`, whose fills equal `bko-nomap`'s by
  sha256, no artifact shows `auto-local`'s 1.0 draw. Deferred because the review that found it
  edits docs only, and a `trace` is a new run.

  **What discharges it:** a `trace` of one `auto-local` 1.0 fill (`e22-auto-local-empty`) showing
  that its draw is `bko-nomap`'s distribution, or the claim narrowed in E22's entry.

  **Trigger:** the next change that edits E22's entry, or unit
  [`paper-novelty`](paper-novelty.md).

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
  new code, outside the docs change that found it.

  **What discharges it:** a widening-off control run of the `codes-auto-local` and `codes-hand`
  families at 0.985, or a reading that splits each fill's widened records from its unwidened ones,
  with E22's entry restated from it.

  **Trigger:** unit [`paper-novelty`](paper-novelty.md), or unit
  [`paper-scarcity`](paper-scarcity.md), whose mapping perturbation draws through the same
  widening, whichever lands first.

- **`cleanup:evaluate/catalogued-dataset-union`: the catalogued datasets' `case` union is
  written four times.** `frame`, `field_rows` and `dataset_releases`
  (`src/bko/evaluate/data_reach.py`) and `_read` (`src/bko/evaluate/data.py`) each spell the
  catalogued datasets as one `case Dataset.SUPPORT2 | ... | Dataset.CRC_NATIONAL` chain before
  `assert_never`:

  ```
  $ grep -c "| Dataset.CRC_NATIONAL" src/bko/evaluate/data_reach.py src/bko/evaluate/data.py
  src/bko/evaluate/data_reach.py:3
  src/bko/evaluate/data.py:1
  ```

  so a new catalogued dataset is four edits where one would do, and a chain that misses it fails
  only through `assert_never` under `make typecheck`. One `TypeIs` guard over a `Literal` alias of
  the catalogued members keeps the exhaustiveness: `ty` narrows the enum past such a guard to
  the remaining members and still fails `assert_never` when the guard is dropped (checked on a
  scratch module, 2026-12-05). Deferred because the CRC change that found it adds members to the
  chains and does not restructure them.

  **What discharges it:** one guard, or one alias the four functions share, naming the catalogued
  datasets once, with `assert_never` still reached in each function and a test that every
  catalogued `Dataset` member passes the guard.

  **Trigger:** the next change that adds a catalogued dataset.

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

- **`cleanup:evaluate/shared-trace-kept-fills`: `shared` and `trace` draw fills again through
  their own paths instead of reading a folder's `fills.jsonl`.** `rows` answers each kept arm
  from the folder's `fills.jsonl` through `kept_runners` (`src/bko/evaluate/fill_store.py`), but
  `_shared` (`src/bko/evaluate/reader_commands.py`) passes `named.arms` to `rescore` as they are,
  so `shared` fits each synthesizer again on every holdout; the `shared.py` module docstring
  states that each baseline is regenerated by its runner. `trace` reaches a baseline through
  `trace_baseline` (`src/bko/evaluate/trace_lines.py`), one line naming its method and seed with
  no draw, and re-draws only `DIRECT_ARMS` fills, which `kept_arm` keeps out of `fills.jsonl`;
  it has nothing to read from the file until it traces a baseline's records. Deferred because the
  stored-fills change scoped `rows` alone, the stage whose fits cost hours.

  **What discharges it:** `shared` answers its kept arms through `kept_runners` over the folder's
  `fills.jsonl`, with a test that a kept fill is not fit again, and `trace` reads a baseline's
  records from `fills.jsonl` if it comes to trace them; or the ADR
  [`research/rebuilt-rows-store`](../docs/adr/research/rebuilt-rows-store.md) states why each
  draws again.

  **Trigger:** the next change to `shared`'s rescore or to how `trace` reads a baseline fill.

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
