# `bench/common/`: what every comparator's script shares

Not a tool: no environment, Make pair or `requirements.txt` of its own. Each comparator's
`bench/<tool>/fit.py` puts this directory first on `sys.path` and runs these modules in its own
environment, so they use the standard library alone and import no `bko` (ADR
[`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).

- `session.py` serves draws after one fit: a `ready` event, then one `drawn` event per JSON-lines
  command, on the private stream `BKO_EVENT_FD` names. A draw that returns a count of rows it
  discarded adds it to its `drawn` event as `dropped`, which the runner logs.
- `fit_script.py` holds the command line every `fit.py` takes (`parser`, its `--device` `cpu` or
  `cuda`) and writes a fit's provenance file (`write_provenance`), with a CUDA fit's GPU, its
  driver as `nvidia-smi` reports it (`driver`), and the wheel's CUDA and torch versions. A fit on
  torch calls `deterministic`, which seeds torch, NumPy and `random`, turns deterministic
  algorithms on and cuDNN's benchmark off. `bench/tabpfn/predict.py` imports it too.

The gate tests both without a tool: `tests/test_bench_session.py` runs the session in a real
child, and `tests/test_repo_gate_bench.py` checks the parser's flags against the ones
`bko.baselines.bench` writes.
