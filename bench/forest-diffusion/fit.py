"""Fit ForestDiffusion once, then serve draws through `bench/common/session.py`.

ForestDiffusion 1.0.6 runs at its constructor's defaults but for `seed`, the arm's seed, `n_jobs`,
the spec's threads, and `label_y`, the frame's label; the spec's parameters, its defaults written
out, are passed as they are. The data iterator keeps its default `n_batch=1`. As the package asks,
each categorical column is factorized to codes 0 to k-1 before the fit and mapped back after each
draw: two codes are binary, more are categorical, one is a constant. Whole-number columns are
integers, so the package rounds them. The package seeds NumPy's global generator in its
constructor and draws from it, so one seed and one sequence of draws give one set of bytes.

One fix of the package's code: its `clean_onehot_data` groups a categorical column's dummies by
the substring `"<i>_"`, so column 2's group also takes column 12's dummies once a frame has
categorical columns at both. `_exact` groups them by the whole prefix before the underscore, which
is what the package's comment says it does, and returns a writable array, which the package's
next step rounds in place and pandas 3's `to_numpy()` does not give; the provenance file's
`implementation` names the fix. Each noise level's model writes a progress line to the fit's log
as it is fitted. It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
NO_CUDA = 1
"""`--probe`'s exit status: this tool runs on the CPU and has no torch."""


def main(argv: list[str] | None = None) -> int:
    """Fit on `--train`, write the provenance file, and serve draws until stdin ends."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    if args.probe:
        return NO_CUDA
    session = importlib.import_module("session")
    np = importlib.import_module("numpy")
    pd = importlib.import_module("pandas")
    model_class = _exact(importlib.import_module("ForestDiffusion").ForestDiffusionModel, np, pd)
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    given = json.loads(Path(args.parameters).read_text(encoding="utf-8"))
    label = schema["label"]
    train = pd.read_csv(args.train).loc[:, [column["name"] for column in schema["columns"]]]
    levels, indexes, x = _encoding(schema, train, np)
    model: dict[str, object] = {}

    def fit() -> None:
        steps = given["parameters"].get("n_t", 50) * train[label].nunique()
        _progress(f"fitting {steps} noise-level models")
        model["forest"] = model_class(
            x.to_numpy(),
            label_y=train[label].to_numpy(),
            **indexes,
            n_jobs=given["threads"],
            seed=args.seed,
            **given["parameters"],
        )

    def draw(rows: int, out: Path) -> None:
        width = len(train.columns)
        values = model["forest"].generate(batch_size=rows) if rows else np.empty((0, width))
        frame = pd.DataFrame(values, columns=[*x.columns, label])
        for name, codes in levels.items():
            frame[name] = codes[frame[name].to_numpy().astype("int64")]
        frame[label] = frame[label].astype(train[label].dtype)
        frame.loc[:, train.columns].to_csv(out, index=False)

    version = metadata.version("forestdiffusion")
    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=f"ForestDiffusion {version}, clean_onehot_data fixed by fit.py's _exact",
        packages=("forestdiffusion", "xgboost", "numpy", "pandas", "scikit-learn", "scipy"),
    )
    return session.serve(fit, draw)


def _encoding(
    schema: dict[str, Any], train: Any, np: Any
) -> tuple[dict[str, Any], dict[str, list[int]], Any]:
    """Each categorical feature's sorted codes, the package's index arguments, and the features.

    The features are float, each categorical one as its code's position, 0 to k-1. A feature's
    index is its position among the columns less the label. Two codes are binary and more
    categorical; a whole-number feature, or a categorical one with a single code, is an integer,
    which the package rounds and clips to the training range.
    """
    features = [column for column in schema["columns"] if column["kind"] != "label"]
    levels = {
        column["name"]: np.sort(train[column["name"]].unique())
        for column in features
        if column["kind"] == "categorical"
    }
    indexes: dict[str, list[int]] = {"bin_indexes": [], "cat_indexes": [], "int_indexes": []}
    for i, column in enumerate(features):
        codes = levels.get(column["name"])
        if codes is not None and len(codes) == 2:
            indexes["bin_indexes"].append(i)
        elif codes is not None and len(codes) > 2:
            indexes["cat_indexes"].append(i)
        elif column["kind"] == "whole" or codes is not None:
            indexes["int_indexes"].append(i)
    x = train.loc[:, [column["name"] for column in features]].astype("float64")
    for name, codes in levels.items():
        x[name] = np.searchsorted(codes, train[name].to_numpy()).astype("float64")
    return levels, indexes, x


def _exact(base: type, np: Any, pd: Any) -> type:
    """`base` with its dummies grouped by their whole column prefix when they are decoded.

    Each noise level's model also writes one line to stderr as it is fitted, which the parent
    keeps in the fit's log, so a fit stopped before `ready` shows how far it got.
    """

    class Exact(base):
        def train_iterator(self, *args: Any, **kwargs: Any) -> Any:
            """The package's own training of one noise level's model, then a progress line."""
            started = time.perf_counter()
            out = super().train_iterator(*args, **kwargs)
            seconds = time.perf_counter() - started
            _progress(f"fitted t={kwargs.get('t')} dim={kwargs.get('dim')} in {seconds:.1f} s")
            return out

        def clean_onehot_data(self, values: Any) -> Any:
            """Each categorical column's code: the argmax over its dummies, the dropped one at 0.5.

            The package's own body, but for the group test, a whole prefix rather than a
            substring, and a writable copy returned: under pandas 3 the package's `to_numpy()` is
            a read-only view, which its `clip_extremes` then fails to round in place.
            """
            if len(self.cat_indexes) == 0:
                return values
            names = self.X_names_after.to_numpy().copy()
            prefixes = [name.split("_")[0] for name in self.X_names_after]
            for prefix in np.unique([p for p, n in zip(prefixes, names, strict=True) if "_" in n]):
                group = np.where(
                    [p == prefix and "_" in n for p, n in zip(prefixes, names, strict=True)]
                )[0]
                half = np.ones((values.shape[0], 1)) * 0.5
                dummies = np.concatenate((half, values[:, group]), axis=1)
                values[:, group[0]] = np.argmax(dummies, axis=1)
                names[group[0]] = prefix
            return pd.DataFrame(values, columns=names)[self.X_names_before].to_numpy(copy=True)

    return Exact


def _progress(line: str) -> None:
    """Write `line` to stderr at once, which the parent keeps in the fit's log."""
    sys.stderr.write(f"forest-diffusion: {line}\n")
    sys.stderr.flush()


if __name__ == "__main__":
    sys.exit(main())
