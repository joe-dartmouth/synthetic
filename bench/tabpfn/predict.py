"""Condition TabPFN v3.5 on a training set and write each test row's P(label 1).

`tabpfn` 10.3.0's `TabPFNClassifier` runs at its defaults but for `model_path`, the pinned
checkpoint the parent fetched and verified, passed as a local file under its published name so the
package reads the model version from it and never downloads; `device`, the spec's; `random_state`,
the seed; and `categorical_features_indices`, the frame's coded columns. The training rows are
every row of `--train`, each weighted equally, with no subsample. Before the fit the script seeds
torch, NumPy and `random`, turns deterministic algorithms on and cuDNN's benchmark off
(`bench/common/fit_script.py`, `deterministic`), and writes the provenance file. It imports no
`bko`; `bko.evaluate.bench_classifier` runs it as a child process and reads `--out` and
`--provenance` (ADR `research/modern-comparators`).
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from importlib import metadata
from pathlib import Path


HERE = Path(__file__).resolve().parent
NO_CUDA = 1
"""`--probe`'s exit status when the environment's torch sees no CUDA."""

LABEL = "label"
"""The training CSV's label column; every other column is a feature, in the test CSV's order."""


def parser() -> argparse.ArgumentParser:
    """The command line: `--probe` alone, or the inputs, the device, the seed and the outputs.

    `--categorical` is the coded features' positions among the features, comma-separated.
    """
    found = argparse.ArgumentParser(description=__doc__)
    found.add_argument("--probe", action="store_true")
    found.add_argument("--train")
    found.add_argument("--test")
    found.add_argument("--weights")
    found.add_argument("--categorical", default="")
    found.add_argument("--device", choices=("cpu", "cuda"))
    found.add_argument("--seed", type=int)
    found.add_argument("--out")
    found.add_argument("--provenance")
    return found


def main(argv: list[str] | None = None) -> int:
    """Write the provenance file, fit on `--train`, and write `--test`'s probabilities to `--out`.

    The provenance file is written before the fit, so a fit that fails still leaves its device,
    hardware and versions; each stage writes a stderr line, which the parent keeps in the log.
    """
    args = parser().parse_args(argv)
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    torch = importlib.import_module("torch")
    if args.probe:
        return 0 if fit_script.cuda_seen(torch, "tabpfn") else NO_CUDA
    weights = Path(args.weights)
    if not weights.is_file():
        msg = f"no weights file at {weights}; the parent fetches and verifies it"
        raise SystemExit(msg)
    fit_script.deterministic(torch, importlib.import_module("numpy"), args.seed)
    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=f"tabpfn {metadata.version('tabpfn')}, weights {weights.name}",
        packages=("tabpfn", "torch", "numpy", "pandas", "scikit-learn"),
        torch=torch,
    )
    pd = importlib.import_module("pandas")
    fit_script.progress("tabpfn", "loading the package and the inputs")
    tabpfn = importlib.import_module("tabpfn")
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    labels = train.pop(LABEL)
    if list(train.columns) != list(test.columns):
        msg = f"the test columns {list(test.columns)} are not the training features"
        raise SystemExit(msg)
    categorical = [int(i) for i in args.categorical.split(",") if i]
    model = tabpfn.TabPFNClassifier(
        model_path=str(weights),
        device=args.device,
        random_state=args.seed,
        categorical_features_indices=categorical or None,
    )
    fit_script.progress("tabpfn", f"fitting on {len(train)} rows")
    model.fit(train.to_numpy(), labels.to_numpy())
    fit_script.progress("tabpfn", f"predicting {len(test)} rows")
    positive = model.predict_proba(test.to_numpy())[:, list(model.classes_).index(1)]
    values = [float(p) for p in positive]
    if len(values) != len(test) or not all(math.isfinite(p) and 0 <= p <= 1 for p in values):
        msg = f"{len(values)} probabilities for {len(test)} rows, or one outside [0, 1]"
        raise SystemExit(msg)
    pd.DataFrame({"probability": positive}).to_csv(args.out, index=False, float_format="%.17g")
    fit_script.progress("tabpfn", "predicted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
