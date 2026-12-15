# `bench/tabpfn/`: TabPFN outside the lock

TabPFN ([`hollmann-2025`](../../docs/literature.md#evaluation-and-failure-modes)) runs here as the
classifier `tabpfn`, from the wheel `tabpfn==10.3.0` with the v3.5 checkpoint
`bko.baselines.bench_weights.TABPFN_3_5` pins, in its own hashed environment on uv's managed Python
3.12 (ADR [`research/modern-comparators`](../../docs/adr/research/modern-comparators.md)). It scores
only the run families `bko.evaluate.panel.EXTRA` names, never the default panel, and never the app:
the checkpoint's licence is non-commercial and personal to each user who accepts it.

- `requirements.in` names the package, torch 2.14.1 and scikit-learn below 1.10, since
  `tabpfn` 10.3.0 imports `is_pandas_df` from `sklearn.utils._dataframe`, which scikit-learn
  1.10.0 lacks; `requirements.txt` is compiled from it with hashes for Python 3.12.
- `predict.py` conditions `TabPFNClassifier` on every training row, with unit weights, at its
  defaults but for the local `model_path`, the device, the seed and the frame's coded columns,
  and writes each test row's P(label 1). It never downloads: the parent fetches and verifies the
  checkpoint and passes its path. It seeds torch, NumPy and `random`, turns deterministic
  algorithms and TF32 on, writes its provenance file through `bench/common/fit_script.py` before
  the fit, writes a stderr line as it loads, fits and predicts, and imports no `bko`;
  `bko.evaluate.bench_classifier` runs it as a child process.
- `tests/test_predict.py` scores the common split (`tests/_baselines_fixtures.py`,
  `common_split`) through the in-lock estimator on CUDA and checks one probability in [0, 1] per
  test row and the fit's record.

`make tabpfn-env` builds `.venv` here; `make tabpfn-test` runs the test on a CUDA host; neither is
part of the gate ([`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md#benchmark-environments)).
