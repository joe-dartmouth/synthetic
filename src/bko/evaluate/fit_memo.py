"""One classifier fit per identical input within a holdout, shared among the arms that ask for it.

Two arms of a holdout whose ordered training rows, weights, test rows, model, settings, seed and
thread pin are equal fit the same classifier, so `FitMemo` keeps the first arm's `Fit` under the
input's key and gives it to each later arm. A key digests the training rows over the frame's
features, label and `SAMPLE_WEIGHT` in their order (`frame_digest`), the memo's test rows, the
model's settings (`settings_digest`), the holdout seed and the thread caps of
`bko.core.child.THREADS` in the environment (`pin_digest`). A stored fit holds its probabilities
as a read-only array, its `on_fit` pair and the warnings its fit raised, which the asking arm
replays as its own. `bko.evaluate.run.score_holdout` builds one memo per call, so no fit crosses
holdouts; the bench models, `out_of_fold`'s folds and a replica's fit are never memoized
(`bko.evaluate.run_scores`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import os
import warnings
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from bko.core.child import THREADS
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.evaluate.classifier import Factory, Model


logger = logging.getLogger("bko.evaluate.run")


@dataclasses.dataclass(frozen=True, slots=True)
class Fit:
    """One classifier fit's results on the memo's test rows.

    Attributes:
        probabilities: Each test row's P(disease), read-only once the memo holds it.
        index: The test rows' index.
        on_fit: The `(n_iter, converged)` pair the fit passed to `on_fit`, or None.
        warnings: The warnings the fit raised, in order.
    """

    probabilities: np.ndarray
    index: pd.Index
    on_fit: tuple[int, bool] | None
    warnings: tuple[warnings.WarningMessage, ...]

    def series(self) -> pd.Series:
        """A fresh series over the probabilities, sharing their array."""
        return pd.Series(
            self.probabilities, index=self.index, name="probability", dtype="float64", copy=False
        )

    def replay(self, on_fit: Callable[[int, bool], None]) -> None:
        """Issue each recorded warning again, then pass the `on_fit` pair to `on_fit`."""
        for warning in self.warnings:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
        if self.on_fit is not None:
            on_fit(*self.on_fit)


def _sha(parts: Iterable[bytes]) -> str:
    """The sha256 of `parts`, each after its length, so no two sequences of parts collide."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.hexdigest()


def _keyed(values: Sequence[object]) -> list[str]:
    """Each value as `type name:repr`, so equal-hashing values of other types stay apart."""
    return [f"{type(value).__qualname__}:{value!r}" for value in values]


def _column_bytes(column: pd.Series) -> list[bytes]:
    """The parts that stand for one column's values, by its dtype's kind."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        categories = "\x1f".join(_keyed(list(dtype.categories)))
        codes = np.ascontiguousarray(column.cat.codes.to_numpy())
        return [categories.encode(), str(dtype.ordered).encode(), codes.tobytes()]
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        values = np.array(column.to_numpy(), dtype=dtype, copy=True)
        values[np.isnan(values)] = math.nan
        return [values.tobytes()]
    if isinstance(dtype, np.dtype) and dtype.kind in "iub":
        return [np.ascontiguousarray(column.to_numpy()).tobytes()]
    keys = _keyed(column.tolist())
    codes, uniques = pd.factorize(pd.Series(keys, dtype=object))
    missing = np.flatnonzero(pd.isna(column).to_numpy()).astype(np.int64)
    return [
        np.ascontiguousarray(codes.astype(np.int64)).tobytes(),
        "\x1f".join(str(unique) for unique in uniques).encode(),
        missing.tobytes(),
    ]


def frame_digest(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """The sha256 of `frame`'s `columns`, in that order, by name, dtype and values; not its index.

    Floats hash with every NaN as one payload; ints and bools as their bytes; a categorical as its
    categories, whether ordered and its codes; any other column as the codes of each value's
    `type name:repr`, the uniques and the positions of its missing values.
    """
    parts: list[bytes] = []
    for name in columns:
        column = frame[name]
        parts += [name.encode(), str(column.dtype).encode(), *_column_bytes(column)]
    return _sha(parts)


def settings_digest(model: Model, factory: Factory, frame: FrameSpec) -> str:
    """The sha256 of the model's value, the factory's qualified name and its built settings.

    The settings are the sorted `name=repr` of each leaf of `factory(frame).get_params(deep=True)`,
    a leaf being a value that is not itself an estimator.
    """
    named = getattr(factory, "__qualname__", None) or type(factory).__qualname__
    module = getattr(factory, "__module__", None) or type(factory).__module__
    params = factory(frame).get_params(deep=True)
    leaves = sorted(
        f"{name}={value!r}" for name, value in params.items() if not hasattr(value, "get_params")
    )
    return _sha(part.encode() for part in (str(model.value), f"{module}.{named}", *leaves))


def pin_digest() -> str:
    """The sha256 of each `THREADS` variable's name and its value in the environment, if set."""
    return _sha(
        part.encode() for name in sorted(THREADS) for part in (name, repr(os.environ.get(name)))
    )


class FitMemo:
    """The fits of one holdout's arms, by their input's key."""

    def __init__(self, test: pd.DataFrame, frame: FrameSpec, seed: int) -> None:
        """Hold the holdout's test rows, read over `frame`'s features, and its seed."""
        self.test = test
        self._frame = frame
        self._seed = seed
        self._test = frame_digest(test, list(frame.features))
        self._fits: dict[str, tuple[Fit, str]] = {}

    def key(self, training: pd.DataFrame, model: Model, factory: Factory) -> str:
        """The key of a fit of `model` built by `factory` on `training` against the test rows."""
        frame = self._frame
        parts = (
            frame_digest(training, [*frame.features, frame.label, SAMPLE_WEIGHT]),
            self._test,
            settings_digest(model, factory, frame),
            str(self._seed),
            pin_digest(),
        )
        return _sha(part.encode() for part in parts)

    def fitted(self, key: str, arm: str, fit: Callable[[], Fit]) -> tuple[Fit, str | None]:
        """The fit under `key` and the arm that made it, or `fit()`'s, kept for `arm`, and None."""
        held = self._fits.get(key)
        if held is not None:
            return held
        made = fit()
        made.probabilities.setflags(write=False)
        self._fits[key] = (made, arm)
        return made, None
