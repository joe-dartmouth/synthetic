"""Fit an adversarial random forest once, then serve draws through `bench/common/session.py`.

ARF comes from `bips-hb/arfpy` at the commit `upstream.lock` names, cloned into `upstream/` by
`make arf-env`, at its constructor's and `forde`'s defaults; `forge(n)` draws. Categorical columns
and the label are passed as pandas categories, so arfpy models them as factors and draws only
observed codes; the other columns are continuous. arfpy draws from NumPy's global generator, which
the seed sets once before the fit, so one seed and one sequence of draws give one set of bytes.
It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import importlib
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status: this tool runs on the CPU and has no torch."""

DERIVED = ":(exclude,glob)**/__pycache__/**"
"""The bytecode Python writes beside the upstream sources it imports, which `_commit` ignores."""


def main(argv: list[str] | None = None) -> int:
    """Fit on `--train`, write the provenance file, and serve draws until stdin ends."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    if args.probe:
        return NO_CUDA
    commit = _commit()
    sys.path.insert(1, str(UPSTREAM))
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

    fit_script.write_provenance(
        Path(args.provenance),
        device=args.device,
        implementation=f"arfpy {commit}",
        packages=("numpy", "pandas", "scikit-learn", "scipy"),
    )
    return session.serve(fit, draw)


def _commit() -> str:
    """The upstream checkout's commit, refused unless it is `upstream.lock`'s and the tree clean.

    Clean means `git status` lists no modified, staged or untracked file but bytecode, so no file
    beside the locked sources is imported from `upstream/`.
    """
    url, commit = (HERE / "upstream.lock").read_text(encoding="utf-8").split()
    head = _git("rev-parse", "HEAD")
    if head != commit:
        msg = f"{UPSTREAM} is at {head}, not {commit}; run make arf-env"
        raise SystemExit(msg)
    changed = _git("status", "--porcelain", "--untracked-files=all", "--", ".", DERIVED)
    if changed:
        msg = f"{UPSTREAM} holds files its commit does not:\n{changed}\nrun make arf-env"
        raise SystemExit(msg)
    return f"{url}@{commit}"


def _git(*argv: str) -> str:
    """`git -C upstream <argv>`'s stripped stdout; its failure ends the script."""
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        ["git", "-C", str(UPSTREAM), *argv],  # ruff: ignore[start-process-with-partial-path]
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        msg = f"git -C {UPSTREAM} {' '.join(argv)} exited {done.returncode}: {done.stderr}"
        raise SystemExit(msg)
    return done.stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
