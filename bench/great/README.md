# `bench/great/`: GReaT outside the lock

GReaT ([`borisov-2023`](../../docs/literature.md#tabular-generators)) runs here as the comparator
arm `great`, from the wheel `be-great==0.0.14` (MIT), in its own hashed environment on uv's
managed Python 3.12, on CUDA (ADR
[`research/language-model-comparators`](../../docs/adr/research/language-model-comparators.md)).
Its base model is GPT-2 medium, the seven files `bko.baselines.bench_weights.GPT2_MEDIUM` pins at
one revision of `openai-community/gpt2-medium`.

- `requirements.in` names the package and torch 2.14.1; `requirements.txt` is compiled from it
  with hashes for Python 3.12.
- `fit.py` links the pinned files the parent verified into one model directory, loads GReaT's
  tokenizer and model from it with `local_files_only=True` (the model with
  `use_safetensors=True` and `use_kernels=False`, so GPT-2 keeps its own layers rather than a
  hub kernel), and fine-tunes at the spec's epochs, batch size and learning rate with
  no `eval_data`, the Trainer seeded with the arm's seed, saving no checkpoint, training under
  bf16 autocast and TF32 and compiling the model with `torch.compile`, which builds against the
  managed Python's headers. Each stratum's
  draw asks one prompt per asked row, as `great_sample` does, naming each given column as GReaT's
  training text does, a band's or code set's value drawn among the training values it admits by
  their training frequency; each distinct prompt's rows are generated together, 100 at a time
  (`BATCH`, GReaT's own `sample` batch), where `great_sample` generates one row per call. A row
  that does not parse, holds a missing value or a code outside its column's codes is dropped, and
  the count goes into the `drawn` event as `dropped`, with one stderr line per draw giving its
  counts. Its provenance file, written once the fit ends, records TF32, bf16, compilation, the
  graphs torch compiled and the generation length under `settings`. It reads its command line,
  draws its prompts' values and writes its rows and provenance file through
  `bench/common/fit_script.py`, and imports no `bko`; `bko.baselines.bench` runs it as a child
  process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` loads GReaT from the pinned files with every socket connection and name
  lookup refused, then fills the common split's quota (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock runner on CUDA with the epochs cut, twice, and checks the
  frame's columns, the quota per cell, equal rows at one seed, the weights in the record, its
  `implementation`, and that torch compiled at least one graph. The gate runs the script's own
  logic, its prompts, load flags, model directory and batched generation, on stand-ins in
  `tests/test_bench_fit_scripts.py`.

`make great-env` builds `.venv` here; `make great-test` runs the test on a CUDA host and fetches
the pinned files into `data/` once; neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
