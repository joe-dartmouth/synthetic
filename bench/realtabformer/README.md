# `bench/realtabformer/`: REaLTabFormer outside the lock

REaLTabFormer ([`solatorio-2023`](../../docs/literature.md#tabular-generators)) runs here as the
comparator arm `realtabformer`, from the wheel `realtabformer==0.2.4` (MIT), in its own hashed
environment on uv's managed Python 3.12, on CUDA (ADR
[`research/language-model-comparators`](../../docs/adr/research/language-model-comparators.md)).
Its tabular model is a GPT-2 of the package's own configuration trained from scratch, so it loads
no weights.

- `requirements.in` names the package, torch 2.14.1 and `transformers<5`: the package's own
  training arguments pass `overwrite_output_dir`, which transformers 5 no longer takes.
  `requirements.txt` is compiled from it with hashes for Python 3.12.
- `fit.py` puts the fields `schema.json`'s `given` names first, since the package conditions on a
  prefix of its columns, passes each coded column as its codes as strings, and trains at the
  spec's parameters, the package's defaults written out, with `train_size=1`, the Trainer seeded
  with the arm's seed and the periodic full saves off; on CUDA it trains under the package's own
  fp16 autocast, with TF32 on. Each stratum's draw draws one value per
  given field for each asked row, among the training values its condition admits by their
  training frequency, and asks `sample(seed_input=...)` once per distinct prefix. It replaces the
  sampler's `process_data` with one that encodes a seed under the training frame's column names
  (`_widened`), which the package's own encodes under other names when the frame has ten columns
  or more. A row holding a missing value or a code outside its column's codes is dropped, and the
  count goes into the `drawn` event as `dropped`, with one stderr line per draw giving its counts
  and, at most once a minute, the prefixes sampled so far. It reads its command line, draws its
  prefixes' values and writes its rows and provenance file through
  `bench/common/fit_script.py`, and imports no `bko`;
  `bko.baselines.bench` runs it as a child process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` trains with the critic's readers recorded and checks that every row they
  read is a training row, then fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner on CUDA with the epochs cut, twice, and checks the
  frame's columns, the quota per cell, equal rows at one seed and the record's `implementation`.
  The gate runs the script's own logic, its column order, seed encoding and empty-sample
  fallback, on stand-ins in `tests/test_bench_fit_scripts.py`.

`make realtabformer-env` builds `.venv` here; `make realtabformer-test` runs the test on a CUDA
host; neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
