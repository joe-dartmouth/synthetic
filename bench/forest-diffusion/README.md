# `bench/forest-diffusion/`: ForestDiffusion outside the lock

ForestDiffusion ([`jolicoeur-martineau-2023`](../../docs/literature.md#tabular-generators)) runs
here as the comparator arm `forest-diffusion`, from the wheel `ForestDiffusion==1.0.6`, in its own
hashed environment on uv's managed Python 3.12 (ADR
[`research/tree-ensemble-comparators`](../../docs/adr/research/tree-ensemble-comparators.md)).
The wheel's `LICENSE.txt` is MIT; its archived source repository has no licence file at its root.

- `requirements.in` names the package; `requirements.txt` is compiled from it with hashes for
  Python 3.12. The package imports LightGBM, which on macOS needs Homebrew's libomp.
- `fit.py` fits `ForestDiffusionModel` at its defaults but for `seed`, `n_jobs`, the spec's
  threads, and `label_y`, the frame's label, with the spec's parameters passed as they are and the
  default `n_batch=1` data iterator, then draws with `generate(batch_size=n)` through
  `bench/common/session.py`. Each categorical column is factorized to codes 0 to k-1, as the
  package asks, and mapped back after each draw. It replaces one method of the package,
  `clean_onehot_data`, whose substring test puts column 12's dummies into column 2's group; the
  replacement groups by the whole prefix and returns a writable array, which the package's next
  step rounds in place and pandas 3's `to_numpy()` does not give; the provenance file's
  `implementation` names the fix. Each noise level's model writes a progress line to stderr as it
  is fitted, which the fit's log keeps. It reads its command line and writes its provenance file
  through `bench/common/fit_script.py`, and imports no `bko`; `bko.baselines.bench` runs it as a
  child process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner with a real fit at the spec's parameters on 2
  threads, twice, and checks the frame's columns, the quota per cell, equal bytes at one seed,
  the record's `implementation` and a progress line in its log.

`make forest-diffusion-env` builds `.venv` here; `make forest-diffusion-test` runs the test;
neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
