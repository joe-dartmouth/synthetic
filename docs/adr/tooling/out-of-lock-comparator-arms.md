---
status: accepted
topic: tooling
created: 2026-12-14
updated: 2027-01-01
---
# Comparator arms outside the lock: one fit per child process, draws on demand, quota in the lock

## Context

The paper's comparators (ARF, ForestDiffusion, TabSyn, CuTS, GReaT, REaLTabFormer, and TabPFN as a
classifier) are published code that the lock cannot hold. The PyPI release `arfpy` 0.1.1 calls
`np.in1d` (`arfpy/arf.py`, line 177), which the locked NumPy 2.5.4 lacks; its repository's commit
`8b63c1b3999981125b4af2828ff52cba8e29169d` calls `np.isin` there. `ForestDiffusion` 1.0.6 calls
`np.random.seed` on the global generator in its constructor and requires XGBoost, LightGBM and
CatBoost. The GPU tools pin older torch, Python 3.8-era code or Hugging Face downloads. A
benchmark tool outside the lock already runs as a script in its own hashed environment for a
reading (ADR [`tooling/benchmark-tools-outside-the-lock`](benchmark-tools-outside-the-lock.md)).
An arm differs from a reading: it is fitted once per holdout and asked for rows many times, a
thin cell is reached by rejection over draws (ADR
[`research/diffusion-baseline`](../research/diffusion-baseline.md), Context), and its rows must
meet the quota, the stratum check and the shortfall rule every in-lock generator meets through
`bko.baselines.synthesizers.fill`. Fits run for hours to days, some on a GPU, and the GPU fits
run on the second and third machines, each Linux on aarch64 with an NVIDIA GB10.

## Decision Drivers

* **Must keep quota, rejection and shortfall on the gate-tested path**, the one in-lock generators
  use.
* **Must keep `uv.lock` unchanged** when a comparator arrives, so the lock and the gate's machine
  requirements stay as they are.
* **Must record each fit's provenance**: seed, implementation, weights, hardware, threads, power
  and wall time (`tasks/direct-index.md`, "Every comparator fit records its provenance").
* **Must fail loudly**: a tool that hangs, crashes or prints into its protocol stops the run.
* **Should cost one layout and one runner per tool**, with no new decision for the next tool.

## Decision

Every comparator arm that is not in the lock runs as a script in `bench/<tool>/` under ADR
[`tooling/benchmark-tools-outside-the-lock`](benchmark-tools-outside-the-lock.md), driven by one
in-lock runner, `bko.baselines.bench`, through one contract:

- **The script.** `bench/<tool>/fit.py` imports no `bko`. Its command line is
  `--train --schema --seed --device --parameters [--weights] --work --provenance`, plus `--probe`,
  which exits 0 only when the environment's torch sees CUDA.
- **The session.** The script fits once, then serves draws over JSON lines through
  `bench/common/session.py`'s `serve(fit, draw, draw_given=None)`, which uses the standard library
  alone, as does `bench/common/fit_script.py`, which holds the command line every script parses
  and writes a fit's provenance file. Each command on stdin is `{"draw": n, "out": path}`;
  a tool that conditions on column values also receives
  `"given": {column: {"in": [codes]} | {"range": [low, high]}}`, which `serve` passes to the
  script's `draw_given`. A command the session cannot read, a `given` of
  another shape, or a `given` to a script with no `draw_given` ends the session with exit status
  2, its reason on stderr; a blank line is skipped. `schema.json` names, beside the frame's
  columns, the fields every stratum's `given` holds, in order (`given`), so a tool that
  conditions on a prefix of its columns can put them first. Events go to a private stream whose
  descriptor the parent passes in `BKO_EVENT_FD`: `ready` (with `fit_seconds`) once the fit
  ends, and `drawn` (with `rows` and the CSV's `sha256`, and `dropped` when the tool reports it)
  per command. `dropped` is the rows the tool generated and discarded as unreadable: a value that
  does not parse, a missing value, or a code outside its column's codes; a row never asked of the
  tool is not dropped. The runner refuses a `dropped` that is not a whole number from 0 to the
  rows asked as a `ToolError`, logs it on each `bench draw` line and totals it in the fit's
  record. The session points the script's stdout, line-buffered, at its stderr, and the parent
  writes the child's stderr to a log file, so nothing the tool prints reaches the event stream.
- **Quota stays in the lock.** The runner asks for rows and keeps them by
  `synthesizers.fill`: quota, the codebook check, rejection by each row's own values, `limit`
  drawn rows and `ShortfallError` with the partial rows. A drawn row whose rounded measured value
  lies outside the training split's range is rejected the same way, counted against `limit` and
  never kept, since a tool such as ARF draws continuous values past the data's extremes and the
  contract check refuses an added row outside them. A conditional tool is asked for each
  stratum in quota order with that stratum's `given`, and every returned row is still keyed in the
  lock and kept only if it is in the stratum. Which tools condition, and through which of their
  own calls, each tool's research ADR names.
- **Failure.** A timeout (`bko.core.child.ChildTimeoutError`, raised once the child's whole
  process group is killed), a crash, a malformed or missing event, or a drawn file whose sha256
  differs from its event's is a `ToolError`. It is never retried, and it stops the run. Each tool
  has its own fit and draw timeouts in its `BenchSpec`; its fit timeout is its ceiling, set from
  its quiet-machine pilot, and a fit past it or a draw past its timeout is recorded did-not-finish
  under ADR [`research/tree-ensemble-comparators`](../research/tree-ensemble-comparators.md),
  Decision 7, which each tool's research ADR applies with its values.
- **Device.** The device is fixed per arm in its `BenchSpec`, `cpu` or `cuda`; no flag sets it. A
  `cuda` arm first runs `fit.py --probe` and raises `ToolError` when CUDA is absent. A fit on
  torch seeds torch, NumPy and `random`, sets deterministic algorithms with cuDNN's benchmark
  off, and turns TF32 on for matrix products and cuDNN (`torch.backends.cuda.matmul.allow_tf32`
  and `torch.backends.cudnn.allow_tf32`) through `bench/common/fit_script.py`'s `deterministic`,
  and records the GPU's name, the
  driver `nvidia-smi` reports, the wheel's CUDA version and torch's in its provenance file; a
  CUDA fit runs under `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
  `CUDA_VISIBLE_DEVICES=0`; its fill's sha256 holds only for the device, driver and torch wheel
  its provenance line records. A `cpu` arm runs under `CUDA_VISIBLE_DEVICES=` and its spec's
  thread caps.
- **The child's environment.** The runner passes `bko.core.child.child_environment` the
  readings' set of ADR [`tooling/benchmark-tools-outside-the-lock`](benchmark-tools-outside-the-lock.md)
  (`PATH`, `HOME`, `TZ=UTC`, `LANG=C.UTF-8`, `LC_ALL=C.UTF-8`), its spec's thread caps for
  OpenMP, vecLib, OpenBLAS and MKL, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, the device's
  variables, and `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` under the fit's work directory
  (`bko.baselines.bench.compile_caches`), and no other, so no credential reaches the tool, no
  weights are downloaded by it, and each fit compiles cold into a directory no other fit shares.
  The child runs in its own process group; a timeout or any error kills the group, and the group
  is killed again once the child exits, so no grandchild outlives the fit.
- **Provenance.** Each fit writes one line to the run folder's `fits.jsonl` role, from the
  provenance file the script writes and the parent's own readings: `kind, holdout, arm, fill,
  seed, tool, implementation, script_sha256, requirements_sha256, freeze_sha256,
  weights[{source, revision, file, sha256}], device, gpu, driver, cuda, torch, platform, machine,
  cpu_count, threads, parameters, settings, power, awake, started, ended, elapsed_seconds,
  fit_seconds, draw_seconds, drawn_rows, dropped_rows, kept_rows, short, error, log_bytes,
  log_tail, versions`. `script_sha256` is the sha256 of the tool's `fit.py`; `parameters` are the
  spec's; `settings`, from the provenance file, holds whether TF32 was on and what else the tool
  ran under beyond its parameters; `dropped_rows` totals the draws' `dropped`, null when the tool
  reports none; `platform`, `machine` and `cpu_count` are the host's, as Python's
  `platform` and `os.cpu_count` read them; `started` and `ended` are UTC. The line is written and
  synced as the fit ends, a failed fit's too: a fit that raises writes its `error`, its child
  fields null, and its log's size and last lines, so a fit that did not finish leaves the progress
  its log shows; a finished fit's `error` is null. The child's log itself lives in a temporary
  directory and is not kept. `score --fits PATH` names the file; it is required when an arm of
  the run is a bench arm and refused otherwise. `panel --fits PATH` names it for a classifier
  outside the lock (`bko.evaluate.bench_classifier`), whose fits `fit_log.recorded` writes the
  same way; it is required when the run's family adds such a model and refused otherwise. `power` is `mains`, `battery` or `none-present`,
  the last on a host with no `BAT*` under `/sys/class/power_supply`.
- **Sources.** A tool whose code is not a released package is cloned at the commit its
  `bench/<tool>/upstream.lock` names, an https:// URL. `make <tool>-env` refuses an existing clone
  of another origin, fetches the commit into one that lacks it, and checks `git rev-parse HEAD`
  against it and that `git status` lists no file but bytecode; the tool's `fit.py` checks the
  commit and the clean tree again before it imports the tool, through
  `bench/common/fit_script.py`'s `upstream_commit`. Every weights file is a `bko.datasets.fetch`
  `Source` with its sha256, fetched by the parent and verified before the script receives its
  path, and loaded from that local path.
- **Environments.** Each bench environment is uv's managed Python 3.12 (`uv venv
  --managed-python`), with its own `ruff.toml` `per-file-target-version` entry; `make <tool>-env`
  refuses an existing `.venv` on any other interpreter, which `--allow-existing` would keep.
  `requirements.in` names packages and `requirements.txt`, from
  `uv pip compile --universal --generate-hashes --python-version 3.12`, is the hashed set.
- **`rows` and `shared`.** `rows` and `shared` read a bench arm's fill from the run's kept fills
  and never fit one: a bench arm with no kept fill exits 3. `trace` names a baseline's method and
  seed and draws none.
- **Power and environment.** `score` with a bench arm refuses on battery, and refuses a bench arm
  whose environment's interpreter is absent or whose upstream clone is off its lock, naming
  `make <tool>-env`, before any download; on macOS it holds `caffeinate -i -s -w <pid>` for the
  run.

## Rationale

Fitting once and drawing on demand keeps one fit per holdout while the lock decides how many rows
it needs, so a tool's rows meet the same quota, codebook and shortfall rules as CTGAN's, and those
rules stay in gate-tested code. A script that fills the quota itself would hold a second copy of
those rules, outside the gate. A separate environment per tool keeps the lock unchanged, which
keeps the `.venv` of a run already in progress valid. A failure is not retried because a retry of
a multi-day fit costs days and a second fit of the same seed is not a different attempt.
`b6-forest-diffusion-empty` is the one exception: two of its fits passed the ceiling while they
shared the machine, and the user chose to run the family again whole (ADR
[`research/tree-ensemble-comparators`](../research/tree-ensemble-comparators.md), Decision 7). The
private event stream exists because upstream training code prints to stdout; a printed line in
the protocol would be read as an event. `rows` and `shared` cannot refit a CUDA arm to the same
bytes on another device, and a refit of a fit that takes up to days is not a re-read, so each
reads the kept fill or refuses.

TF32 sits in the shared `deterministic` so every torch tool runs float32 matrix products on the
tensor cores under one rule; with deterministic algorithms on it is as fixed per seed as float32,
and it shortens TabSyn's and GReaT's measured fits, as ADRs
[`research/modern-comparators`](../research/modern-comparators.md) and
[`research/language-model-comparators`](../research/language-model-comparators.md) record.
Every environment is
built on uv's managed Python because GReaT's `torch.compile` builds a C extension against
Python's headers, which a distribution's interpreter may ship without; one rule for every
comparator costs nothing where the managed 3.12 is already installed and a download where it is
not.

## Consequences

**Gained**: a comparator joins with a `bench/<tool>/` directory, a `BenchSpec`, a `Method` key and
a Make pair; its rows are kept by the same code as every in-lock generator's; each fit's
provenance is one line in the run folder.
**Accepted**: the scripts are neither type-checked nor covered, and their real tests run only
under `make <tool>-test`; a CUDA fill reproduces only on the device, driver and wheel it was drawn
on; a bench run that stops on a `ToolError` must be relaunched into a new folder; a run with a
bench arm needs `--fits` and a run folder with its kept fills before `rows` or `shared` can read
it.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Quota and rejection in each script | A second copy of the fill rules per tool, outside the gate; one shortfall path is tested once | 2026-12-14 |
| One environment shared by every comparator | The tools pin conflicting torch, NumPy and boosting versions; one tool's pin would hold the others back | 2026-12-14 |
| A host's own Python 3.12 for the environments | A distribution's interpreter may lack `Python.h`, and `torch.compile` then fails to build its driver | 2026-12-15 |
| Strict float32, TF32 off, for every torch tool | TF32 is as fixed per seed under deterministic algorithms and shortens TabSyn's and GReaT's fits (Rationale) | 2026-12-15 |
| A device flag on `score` | A flag that changes a value makes two runs of one name differ; the device is part of the arm (`BenchSpec`) | 2026-12-14 |
| Joining the lock, ARF and ForestDiffusion included | `arfpy` 0.1.1 calls `np.in1d`, absent from the locked NumPy; ForestDiffusion seeds the global generator and adds three boosting libraries; a lock change during a running sweep invalidates its `.venv` | 2026-12-14 |
| A fixed oversample per fill | Rows drawn blind of the shortfall either waste a draw or fall short; drawing on demand asks for what is missing | 2026-12-14 |
| One shared 7-day fit ceiling, 604,800 s | A stalled fit holds its machine for a week before the run stops; each tool's ceiling comes from its quiet-machine pilot (ADR `research/tree-ensemble-comparators`, Rationale) | 2026-12-21 |
| Retrying a failed fit | A multi-day fit retried costs days, and the same seed gives no new attempt | 2026-12-14 |

## Enforcement

- Owner: `src/bko/baselines/bench.py`, `src/bko/baselines/bench_spec.py`,
  `src/bko/baselines/bench_given.py`, `src/bko/baselines/bench_files.py`, `src/bko/core/child.py`,
  `bench/common/session.py`, `bench/common/fit_script.py`, `src/bko/evaluate/fit_log.py`
  (`recorded`), `src/bko/evaluate/bench_classifier.py`, `src/bko/evaluate/fill_store.py`
- Pinned by: `tests/test_baselines_bench.py` (no credential in the child's environment, the fit
  timeout, no retry of a `ToolError`, the shortfall with partial rows, the output contract, a row
  past the split's range rejected, equal draw commands for one request, a drawn file's sha256,
  the CUDA probe, a weights file's sha256, the conditional arm's stratum check, its asking again after an empty draw,
  its warning on idle asks and `given_of`,
  and the `given` fields in `schema.json`), `tests/test_baselines_bench_given.py`
  (each band's edges, a fractional field's included, the draw limit and `given_fields`),
  `tests/test_baselines_bench_files.py` (the provenance, drawn-file, event and environment
  checks), `tests/test_core_child.py` (the group killed at the timeout, on an interrupt and
  after a clean exit; an event after 1 MB of stderr; a signal's name), `tests/test_bench_session.py`
  (the session's events, exit codes, malformed and blank lines, a draw's `dropped` count, and a
  fit's prints kept off the event stream and line-buffered into its log),
  `tests/test_bench_contract.py` (a fake `fit.py` through the real session and runner),
  `tests/test_baselines_bench_records.py` (a finished fit's host, script, times and log; a failed
  fit's record with its error and log; each draw's `dropped` refused unless a count within the
  draw, logged and totalled; the spec's parameters and the tool's settings),
  `tests/test_evaluate_fit_log.py` (one line per
  fit with every provenance field, written as it is added; a failed fit's line; `--fits`
  required and refused; refusal on battery), `tests/test_evaluate_launch.py` (`launch` passes
  `--fits` for a run with a bench arm and only then), `test_rows_never_fits_a_bench_arm` in
  `tests/test_evaluate_fill_store.py`, `tests/test_evaluate_shared_kept.py` (`shared` reads kept
  fills and never fits a bench arm), `tests/test_repo_gate_bench.py` (each `bench/<tool>/` holds
  its files, a Make pair and a `ruff.toml` entry; no module of a tool but its tests imports `bko`,
  and `fit.py` parses the flags the runner passes; the clone checks),
  `tests/test_bench_fit_scripts.py` (the shared clean-checkout check each cloned
  tool calls); outside the gate, each `bench/<tool>/tests/test_fit.py` under `make <tool>-test`

## Reversal Conditions

A comparator's pinned requirements resolve with `uv lock` together with the project's on Python
3.14, and the gate passes with it installed: that tool could then join the lock as an extra under
ADR [`tooling/uv-ruff-ty`](uv-ruff-ty.md). Or a tool's fit, run twice at one seed on one CUDA
device, gives fills with different sha256: the CUDA determinism this record relies on fails, and
the fill's digest no longer identifies it.

## Related

- [Benchmark tools in `bench/<tool>/`, each in a hashed environment outside the lock](benchmark-tools-outside-the-lock.md)
- [Run folders](run-folders.md)
- [Tree-ensemble comparators](../research/tree-ensemble-comparators.md)
- [The rebuilt rows store](../research/rebuilt-rows-store.md)
