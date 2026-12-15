# `bench/common/`: what every comparator's script shares

Not a tool: no environment, Make pair or `requirements.txt` of its own. Each comparator's
`bench/<tool>/fit.py` puts this directory first on `sys.path` and runs these modules in its own
environment, so they use the standard library alone and import no `bko` (ADR
[`tooling/out-of-lock-comparator-arms`](../../docs/adr/tooling/out-of-lock-comparator-arms.md)).

- `session.py` serves draws after one fit: a `ready` event, then one `drawn` event per JSON-lines
  command, on the private stream `BKO_EVENT_FD` names. A draw that returns a count of rows it
  discarded adds it to its `drawn` event as `dropped`, which the runner logs.
- `fit_script.py` holds the command line every `fit.py` takes (`parser`, its `--device` `cpu` or
  `cuda`) and writes a fit's provenance file (`write_provenance`), with a CUDA fit's GPU, its driver
  as `nvidia-smi` reports it (`driver`), and the wheel's CUDA and torch versions. A fit on torch
  calls `deterministic`, which seeds torch, NumPy and `random`, turns deterministic algorithms on
  and cuDNN's benchmark off, and turns TF32 on for matrix products and cuDNN. A tool cloned at its
  `upstream.lock` commit checks its checkout through `upstream_commit`, which refuses another commit
  or a file the commit does not hold. `progress` writes one `<tool>: <line>` stderr line, which the
  parent keeps in the fit's log; `cuda_seen` answers `--probe` and, when torch sees no CUDA, writes
  torch's version and CUDA build, as `driver` writes why `nvidia-smi` could not be read.
  `bench/tabpfn/predict.py` imports it too.

The gate tests them without a tool: `tests/test_bench_session.py` runs the session in a real
child, `tests/test_repo_gate_bench.py` checks the parser's flags against the ones
`bko.baselines.bench` writes, and `tests/test_bench_fit_scripts.py` runs `upstream_commit` on a
real git repository and the rest of `fit_script.py` on a stand-in torch.
