"""Fit an adversarial random forest once, then serve draws through `bench/common/session.py`.

ARF comes from `bips-hb/arfpy` at the commit `upstream.lock` names, cloned into `upstream/` by
`make arf-env`, at its constructor's and `forde`'s defaults; `forge(n)` draws. Categorical columns
and the label are passed as pandas categories, so arfpy models them as factors and draws only
observed codes; the other columns are continuous. arfpy draws from NumPy's global generator, which
the seed sets once before the fit, so one seed and one sequence of draws give one set of bytes.
`forge` draws a leaf of zero spread as its value, the intent arfpy's comment states, also where
the pinned SciPy refuses the leaf's NaN bound or scale; every other leaf keeps SciPy's bytes
(`_point_mass`), and each call with such a leaf writes one stderr line counting them.
It imports no `bko` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
NO_CUDA = 1
"""`--probe`'s exit status: this tool runs on the CPU and has no torch."""


def _point_mass(np: Any, stats: Any, progress: Callable[[str, str], None]) -> Any:
    """`stats.truncnorm` for arfpy's `forge`, drawing each leaf SciPy refuses as its `loc`.

    SciPy refuses the whole call when any leaf's scale is NaN, from a one-record leaf, or its
    bound is NaN, from a zero spread whose mean sits on that bound (0/0); it already draws a leaf
    of zero scale and infinite bounds as its `loc`. Each refused leaf becomes such a leaf, in the
    same single `rvs(size=n)` call: SciPy draws one uniform per leaf, so every other leaf keeps
    its value, and a call it accepts passes through unchanged, its bytes arfpy's own. It treats a
    negative scale or equal finite bounds, which SciPy also refuses, the same way, though arfpy's
    standard deviations and its leaf's min and max never give either. A call with
    a refused leaf writes one `progress` line counting them; an accepted call writes none.
    """

    def truncnorm(a: Any, b: Any, loc: Any, scale: Any) -> SimpleNamespace:
        def rvs(size: int) -> Any:
            """One draw per leaf, at `size` leaves."""
            low = np.asarray(a, dtype=float)
            high = np.asarray(b, dtype=float)
            spread = np.asarray(scale, dtype=float)
            if spread.shape != (size,):
                raise ValueError(f"truncnorm asked for {size} draws over {spread.shape} leaves")
            refused = ~((low < high) & (spread >= 0))
            if not refused.any():
                return stats.truncnorm(a=a, b=b, loc=loc, scale=scale).rvs(size=size)
            nan_scale = int(np.isnan(spread).sum())
            nan_bound = int((refused & ~np.isnan(spread) & (np.isnan(low) | np.isnan(high))).sum())
            other = int(refused.sum()) - nan_scale - nan_bound
            progress(
                "arf",
                f"point-mass leaves={int(refused.sum())} of {size} nan_scale={nan_scale} "
                f"nan_bound={nan_bound} other={other}",
            )
            return stats.truncnorm(
                a=np.where(refused, -np.inf, low),
                b=np.where(refused, np.inf, high),
                loc=np.asarray(loc, dtype=float),
                scale=np.where(refused, 0.0, spread),
            ).rvs(size=size)

        return SimpleNamespace(rvs=rvs)

    return truncnorm


def install(arf_module: Any, np: Any, stats: Any, progress: Callable[[str, str], None]) -> None:
    """Point `arf_module`'s `scipy` at a namespace whose `stats.truncnorm` is `_point_mass`'s.

    The namespace holds `stats.truncnorm` alone, which is safe only while arfpy reaches SciPy
    through that one name: so it refuses a module whose `scipy` is not SciPy, whose source uses
    `scipy.` anywhere but one `scipy.stats.truncnorm(` call, or whose `arf.forge` lacks that call.
    SciPy itself stays as it is for every other caller.
    """
    source = inspect.getsource(arf_module)
    forge = inspect.getsource(arf_module.arf.forge)
    reached = getattr(getattr(getattr(arf_module, "scipy", None), "stats", None), "truncnorm", None)
    if (
        reached is not stats.truncnorm
        or source.count("scipy.") != 1
        or forge.count("scipy.stats.truncnorm(") != 1
    ):
        raise RuntimeError(
            "arfpy no longer reaches SciPy through one scipy.stats.truncnorm call in forge; "
            "fit.py's point-mass truncnorm would not cover it"
        )
    arf_module.scipy = SimpleNamespace(
        stats=SimpleNamespace(truncnorm=_point_mass(np, stats, progress))
    )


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
    install(arf_module, np, stats, fit_script.progress)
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
        implementation=f"arfpy {commit}, forge's truncnorm drawn by fit.py's _point_mass",
        packages=("numpy", "pandas", "scikit-learn", "scipy"),
    )
    return session.serve(fit, draw)


if __name__ == "__main__":
    sys.exit(main())
