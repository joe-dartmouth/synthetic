---
status: accepted
topic: tooling
created: 2026-11-24
updated: 2026-12-15
---
# Benchmark tools in `bench/<tool>/`, each in a hashed environment outside the lock

## Context

The study scores fills under published benchmark tools beside its own measures
([`docs/RESEARCH.md`](../../RESEARCH.md#published-comparisons)), and runs published generators as
comparator arms beside its own. Such a tool brings what the
pipeline has no other use for: SynthEval imports LightGBM, whose macOS wheel loads Homebrew's
`libomp` at import. PyPI holds SDNist 2.3.0 and 2.4
([PyPI metadata](https://pypi.org/pypi/sdnist/json), read 2026-12-05); the NIST CRC archive's
reports name 2.3.0, whose exact scipy 1.10.1 requirement needs Python below 3.12 (ADR
[`research/crc-acs-comparison`](../research/crc-acs-comparison.md)). The project's
environment is one lock, installed exactly by `make setup`, type-checked and covered by the gate,
which needs no system library and runs on Python 3.14. ManimGL already runs outside that lock in
a hashed environment under `video/` (ADR [`tooling/video-scenes-outside-the-lock`](video-scenes-outside-the-lock.md)).
ARF's released package calls a NumPy function the locked NumPy lacks, and ForestDiffusion seeds
NumPy's global generator and requires three boosting libraries (ADR
[`research/tree-ensemble-comparators`](../research/tree-ensemble-comparators.md)).

## Decision Drivers

* **Must keep `make check` runnable on a machine with nothing but the interpreter and the lock.**
* **Must install the same tool on every machine**, from hashes.
* **Must keep `bko`'s side of a benchmark reading or arm in the gate**: the export of its inputs,
  the call, the parsing of what the tool returns, and for an arm the quota and the stratum
  check.
* **Should give every benchmark tool one layout**, so a second tool costs no new decision.

## Decision

A tool joins the lock as an extra only when the gate can import it with nothing but the
interpreter and the lock. A tool that needs a system library, a different Python, or packages the
gate has no other use for runs in a hashed environment outside the lock, as ManimGL does.

- **Layout.** `bench/<tool>/` holds `requirements.in`, a hashed `requirements.txt`, one script
  that imports no `bko`, the script's own test and a README; a tool whose upstream imports a
  package its environment cannot hold may keep a local stand-in package beside the script, which
  imports no `bko` either, as TabSyn's `zero/` does. `bench/common/` is no tool: it
  holds the standard-library modules every comparator's script shares, with a README, and no
  environment or Make pair. `requirements.txt` is compiled with
  `uv pip compile bench/<tool>/requirements.in --universal --python-version 3.14 --generate-hashes -o bench/<tool>/requirements.txt`
  (another Python where the tool needs one).
- **Make targets.** `make <tool>-env` runs `uv venv bench/<tool>/.venv`, then
  `uv pip sync --require-hashes --only-binary :all:` from `requirements.txt`, as `make video-env`
  does; `make <tool>-test` runs the script's test with that environment's interpreter. Neither is
  part of the gate.
- **The call.** `bko` runs the script as a subprocess through an injectable runner, in its own
  process group with a timeout that kills the whole group, and an environment of `PATH`, `HOME`,
  `TZ=UTC`, `LANG=C.UTF-8` and `LC_ALL=C.UTF-8` (`bko.datasets.synthea_run.CHILD_ENVIRONMENT`) and
  thread caps only, so no credential reaches the tool; a reading's caps are `OMP_NUM_THREADS=1`
  and `VECLIB_MAXIMUM_THREADS=1`, and a comparator arm adds its own caps and variables (ADR
  [`tooling/out-of-lock-comparator-arms`](out-of-lock-comparator-arms.md)).
  `bko.evaluate.bench_runner` holds the runner and the metric map's shape check every reading
  shares. `bko.core.child` is one process-control module: its `child_environment` is imported by
  `bko.datasets`, `bko.ontology`, `bko.evaluate` and `bko.baselines`, its `run` by the readings,
  and its long-lived `Session` by the comparator arms' runner `bko.baselines.bench` alone, kept
  beside them so the environment and group-kill rule has one home. It exports the script's inputs
  to a temporary directory, logs each input's sha256, and refuses with exit 2, naming
  `make <tool>-env`, when the environment is absent.
- **Arms.** A comparator arm follows this layout with one script, `fit.py`, which fits once and
  draws on demand under the contract of ADR
  [`tooling/out-of-lock-comparator-arms`](out-of-lock-comparator-arms.md).
- **The tests.** `bko`'s side of a reading or arm is tested in the gate without the tool; the script's
  real test runs under `make <tool>-test`, and a PR that changes the script says it ran.
- **The gate's reach.** The gate lints `bench/` and holds it to the size cap; it neither
  type-checks nor covers it.

## Rationale

An extra in `uv.lock` is installed by `make setup` on every machine, so a tool that needs a system
library would make the gate fail where the library is absent, and a tool on another Python cannot
share the lock at all. A hashed environment per tool keeps the lock and the gate's machine
requirements as they are and still installs the same packages everywhere. Running the script as a
subprocess keeps the tool out of `bko`'s imports, so `bko` stays typed and covered, and its side
of the reading can be tested without the tool; the script's real test is the one step the gate
cannot run, so it has its own Make target.

## Consequences

**Gained**: the lock, `make setup` and the gate's requirements do not change when a benchmark tool
arrives; each tool installs from hashes; every tool reads its inputs the same way.
**Accepted**: a benchmark script is neither type-checked nor covered, and its real test runs only
when someone runs `make <tool>-test`. Each tool's environment must be rebuilt when its
`requirements.txt` changes.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A locked extra for SynthEval | Every machine that runs `make check` would need `brew install libomp`, because LightGBM loads it at import on macOS | 2026-11-24 |
| `make setup` installing Homebrew packages | The gate needs no system library today, and `make setup` installs only from the lock | 2026-11-24 |
| One environment shared by every benchmark tool | SDNist 2.3.0 needs Python below 3.12, while SynthEval resolves on 3.14 | 2026-11-24 |

## Enforcement

- Owner: `Makefile` (`syntheval-env`, `syntheval-test`, `sdnist-env`, `sdnist-test`, `arf-env`,
  `arf-test`, `forest-diffusion-env`, `forest-diffusion-test`, `tabsyn-env`, `tabsyn-test`,
  `cuts-env`, `cuts-test`, `tabpfn-env`, `tabpfn-test`, `great-env`, `great-test`,
  `realtabformer-env`, `realtabformer-test`),
  `tools/check_file_size.py`,
  `bench/syntheval/requirements.txt`, `bench/sdnist/requirements.txt`,
  `src/bko/evaluate/bench_runner.py`, `src/bko/evaluate/syntheval_reading.py`,
  `src/bko/core/child.py`, `src/bko/baselines/bench.py`
- Pinned by: `tests/test_repo_gate.py` (the `syntheval-env` and `syntheval-test` recipes; the
  `sdnist-env` and `sdnist-test` recipes, `sdnist==2.3.0` among the hashed pins),
  `tests/test_repo_gate_bench.py` (each comparator's `bench/<tool>/` files and Make pair),
  `tests/test_file_size.py` (the `bench/` cap, `CAPS` in `tools/check_file_size.py`; ruff's
  configuration reaches `bench/`), `tests/test_evaluate_syntheval.py` (a fake runner for the
  export, the call and the parsing; the runner's environment and timeout; the missing
  environment; a failing script; the script parsed with `ast`, its imports and its flags against
  `score_argv`), `tests/test_evaluate_bench_runner.py` (the group killed at the timeout, a
  sleeping grandchild included, the output so far named, the metric map's shape); outside the
  gate, `bench/syntheval/tests/test_score.py` under
  `make syntheval-test`

## Reversal Conditions

**LightGBM's macOS wheel ships its own OpenMP runtime**: `python -c "import lightgbm"` succeeds on
a machine with no `libomp`. SynthEval could then join the lock as an extra under ADR
[`tooling/uv-ruff-ty`](uv-ruff-ty.md).

## Related

- [Demo video scenes in `video/`, with ManimGL outside the lock](video-scenes-outside-the-lock.md)
- [uv, ruff and ty](uv-ruff-ty.md)
- [Comparator arms outside the lock](out-of-lock-comparator-arms.md)
- [The NIST CRC ACS comparison: SDNist 2.3.0 on Python 3.11, the excerpts as one verified bundle, a replica written back in the excerpt's coding](../research/crc-acs-comparison.md)
