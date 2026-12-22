"""Fit an adversarial random forest once, then serve draws through `bench/common/session.py`.

ARF comes from `bips-hb/arfpy` at the commit `upstream.lock` names, cloned into `upstream/` by
`make arf-env`, at its constructor's and `forde`'s defaults; `forge(n)` draws. Categorical columns
and the label are passed as pandas categories, so arfpy models them as factors and draws only
observed codes; the other columns are continuous. arfpy draws from NumPy's global generator, which
the seed sets once before the fit, so one seed and one sequence of draws give one set of bytes.
`forge` draws a leaf of zero spread as its value, the intent arfpy's comment states, also where
the pinned SciPy refuses the leaf's NaN bound or scale; every other leaf keeps SciPy's bytes
(`_point_mass`).
It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status: this tool runs on the CPU and has no torch."""


def _point_mass(np: Any, stats: Any) -> Any:
    """`stats.truncnorm` for arfpy's `forge`, drawing each leaf SciPy refuses as its `loc`.

    SciPy refuses the whole call when any leaf's scale is NaN, from a one-record leaf, or its
    bound is NaN, from a zero spread whose mean sits on that bound (0/0); it already draws a leaf
    of zero scale and infinite bounds as its `loc`. Each refused leaf becomes such a leaf, in the
    same single `rvs(size=n)` call: SciPy draws one uniform per leaf, so every other leaf keeps
    its value, and a call it accepts passes through unchanged, its bytes arfpy's own.
    """

    class PointMass:
        def __init__(self, a: Any, b: Any, loc: Any, scale: Any) -> None:
            self.a, self.b, self.loc, self.scale = a, b, loc, scale

        def rvs(self, size: int) -> Any:
            """One draw per leaf, at `size` leaves."""
            a = np.asarray(self.a, dtype=float)
            b = np.asarray(self.b, dtype=float)
            scale = np.asarray(self.scale, dtype=float)
            refused = ~((a < b) & (scale >= 0))
            if not refused.any():
                return stats.truncnorm(a=self.a, b=self.b, loc=self.loc, scale=self.scale).rvs(
                    size=size
                )
            if scale.shape != (size,):
                raise ValueError(f"size {size} for {scale.shape} leaves")
            return stats.truncnorm(
                a=np.where(refused, -np.inf, a),
                b=np.where(refused, np.inf, b),
                loc=np.asarray(self.loc, dtype=float),
                scale=np.where(refused, 0.0, scale),
            ).rvs(size=size)

    return PointMass


def main(argv: list[str] | None = None) -> int:
    """Fit on `--train`, write the provenance file, and serve draws until stdin ends."""
    sys.path.insert(0, str(HERE.parent / "common"))
    fit_script = importlib.import_module("fit_script")
    args = fit_script.parser(__doc__).parse_args(argv)
    if args.probe:
        return NO_CUDA
    commit = fit_script.upstream_commit(HERE, "arf")
    sys.path.insert(1, str(UPSTREAM))
    session = importlib.import_module("session")
    np = importlib.import_module("numpy")
    pd = importlib.import_module("pandas")
    arf_module = importlib.import_module("arfpy.arf")
    stats = importlib.import_module("scipy.stats")
    arf_module.scipy = SimpleNamespace(stats=SimpleNamespace(truncnorm=_point_mass(np, stats)))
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


if __name__ == "__main__":
    sys.exit(main())
