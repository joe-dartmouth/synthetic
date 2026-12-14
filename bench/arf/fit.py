"""Fit an adversarial random forest once, then serve draws through `bench/common/session.py`.

ARF comes from `bips-hb/arfpy` at the commit `upstream.lock` names, cloned into `upstream/` by
`make arf-env`, at its constructor's and `forde`'s defaults; `forge(n)` draws. Categorical columns
and the label are passed as pandas categories, so arfpy models them as factors and draws only
observed codes; the other columns are continuous. arfpy draws from NumPy's global generator, which
the seed sets once before the fit, so one seed and one sequence of draws give one set of bytes.
It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status: this tool runs on the CPU and has no torch."""


def main(argv: list[str] | None = None) -> int:
    """Fit on `--train`, write the provenance file, and serve draws until stdin ends."""
    args = _parser().parse_args(argv)
    if args.probe:
        return NO_CUDA
    commit = _commit()
    sys.path[:0] = [str(HERE.parent / "common"), str(UPSTREAM)]
    session = importlib.import_module("session")
    np = importlib.import_module("numpy")
    pd = importlib.import_module("pandas")
    arf_module = importlib.import_module("arfpy.arf")
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    parameters = json.loads(Path(args.parameters).read_text(encoding="utf-8"))["parameters"]
    columns = [column["name"] for column in schema["columns"]]
    factors = [column["name"] for column in schema["columns"] if "codes" in column]
    train = pd.read_csv(args.train).loc[:, columns]
    for name in factors:
        train[name] = train[name].astype("category")
    model: dict[str, object] = {}

    def fit() -> None:
        np.random.seed(args.seed)
        forest = arf_module.arf(train, **parameters)
        forest.forde()
        model["forest"] = forest

    def draw(rows: int, out: Path) -> None:
        drawn = model["forest"].forge(rows) if rows else train.iloc[:0]
        frame = pd.DataFrame({name: drawn[name] for name in columns})
        for name in factors:
            frame[name] = frame[name].astype(train[name].cat.categories.dtype)
        frame.to_csv(out, index=False)

    _provenance(Path(args.provenance), args.device, f"arfpy {commit}")
    return session.serve(fit, draw)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--train")
    parser.add_argument("--schema")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu",))
    parser.add_argument("--parameters")
    parser.add_argument("--weights", action="append", default=[])
    parser.add_argument("--work")
    parser.add_argument("--provenance")
    return parser


def _commit() -> str:
    """The upstream checkout's commit, refused unless it is the one `upstream.lock` names."""
    url, commit = (HERE / "upstream.lock").read_text(encoding="utf-8").split()
    head = (UPSTREAM / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    if head != commit:
        msg = f"{UPSTREAM} is at {head}, not {commit}; run make arf-env"
        raise SystemExit(msg)
    return f"{url}@{commit}"


def _provenance(path: Path, device: str, implementation: str) -> None:
    """Write the fit's implementation, environment digest, device and versions to `path`."""
    installed = sorted(
        f"{dist.metadata['Name'].lower()}=={dist.version}" for dist in metadata.distributions()
    )
    names = ("numpy", "pandas", "scikit-learn", "scipy")
    record = {
        "implementation": implementation,
        "freeze_sha256": hashlib.sha256("\n".join(installed).encode()).hexdigest(),
        "device": device,
        "gpu": None,
        "driver": None,
        "cuda": None,
        "torch": None,
        "versions": {"python": platform.python_version()}
        | {name: metadata.version(name) for name in names},
    }
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
