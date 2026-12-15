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
  draw is one `great_sample` prompt per asked row, naming each given column as GReaT's training
  text does, a band's or code set's value drawn among the training values it admits by their
  training frequency; a row that does not parse, holds a missing value or a code outside its
  column's codes is dropped, and the rows asked and not written go into the `drawn` event as
  `dropped`. It reads its command line and writes its provenance file through
  `bench/common/fit_script.py`, and imports no `bko`; `bko.baselines.bench` runs it as a child
  process (ADR
  [`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).
- `tests/test_fit.py` checks the row parser and the prompts in the lock's interpreter, loads
  GReaT from the pinned files with every socket connection refused, then fills the common split's
  quota (`tests/_baselines_fixtures.py`, `common_split`) through the in-lock runner on CUDA with
  the epochs cut, twice, and checks the frame's columns, the quota per cell, equal rows at one
  seed, the weights in the record and its `implementation`.

`make great-env` builds `.venv` here; `make great-test` runs the test on a CUDA host and fetches
the pinned files into `data/` once; neither is part of the gate
([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
