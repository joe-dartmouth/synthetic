"""One classifier fit per identical input within a holdout, shared among the arms that ask for it.

Two arms of a holdout whose ordered training rows, weights, test rows, model, settings, seed and
thread pin are equal fit the same classifier, so `FitMemo` keeps the first arm's `Fit` under the
input's key and gives it to each later arm. A key digests the training rows over the frame's
features, label and `SAMPLE_WEIGHT` in their order (`frame_digest`, computed once per training
frame), the memo's test rows, the model's settings (`settings_digest`), the holdout seed and the
thread caps of `bko.core.child.THREADS` in the environment (`pin_digest`). A setting no text can
stand for, an object array or a repr that holds an object address or a truncation marker
(`UNSTABLE`), gives a key no other fit shares, logged once per memo and model on a
`fit memo unshared holdout=%d model=%s param=%s` line. `frame_digest` reads values by dtype rather
than reusing `bko.datasets.frames.digest`, whose CSV text holds the index and renders unequal
dtypes and NaN payloads alike.

A stored fit holds its probabilities as a read-only array, its `on_fit` pair, the warnings shown
while it ran, each with its module (`showing`), and how many of them were shown before `on_fit`.
The arm that makes a fit shows its warnings and passes its pair live; a later arm replays them in
that order (`Fit.replay`). `bko.evaluate.run.score_holdout` builds one memo per call and logs its
`fit memo holdout=%d fits=%d hits=%d` tally, so no fit crosses holdouts; the bench models,
`out_of_fold`'s folds and a replica's fit are never memoized (`bko.evaluate.run_scores`).

The memo and `showing` assume one thread per holdout, its arms scored in turn: `showing` swaps
`warnings.showwarning` for the process while a fit runs, as `warnings.catch_warnings` does. The
app holds one action per process (`bko.app.page.ACTION_LOCK`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import logging
import math
import os
import re
import sys
import uuid
import warnings
from collections.abc import Callable, Generator, Iterable, Sequence
from typing import TextIO, cast

import numpy as np
import pandas as pd

from bko.core.child import THREADS
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.evaluate.classifier import Factory, Model


logger = logging.getLogger("bko.evaluate.run")

UNSTABLE = re.compile(r" at 0x[0-9A-Fa-f]+|\.\.\.")
"""An object address or numpy's truncation marker in a setting's repr: no digest stands for it."""


@dataclasses.dataclass(frozen=True, slots=True)
class Shown:
    """One warning shown while a fit ran, with the module the filters matched it under.

    Attributes:
        message: The warning.
        category: Its category.
        filename: The file it is attributed to.
        lineno: The line it is attributed to.
        module: The module whose `__file__` is `filename`, else the name `warn_explicit` derives
            from `filename`.
    """

    message: Warning
    category: type[Warning]
    filename: str
    lineno: int
    module: str

    def issue(self) -> None:
        """Issue it again under its module, through the filters, with a registry of its own."""
        registry: dict[str | tuple[str, type[Warning], int], int] = {}
        warnings.warn_explicit(
            self.message,
            self.category,
            self.filename,
            self.lineno,
            module=self.module,
            registry=registry,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Fit:
    """One classifier fit's results on the memo's test rows.

    Attributes:
        probabilities: Each test row's P(disease), read-only once the memo holds it.
        index: The test rows' index.
        on_fit: The first `(n_iter, converged)` pair the fit passed to `on_fit`, or None.
        warnings: The warnings shown while it ran, in order.
        split: How many of `warnings` were shown before its `on_fit` pair.
    """

    probabilities: np.ndarray
    index: pd.Index
    on_fit: tuple[int, bool] | None
    warnings: tuple[Shown, ...]
    split: int

    def series(self) -> pd.Series:
        """A fresh series over the probabilities, sharing their array."""
        return pd.Series(
            self.probabilities, index=self.index, name="probability", dtype="float64", copy=False
        )

    def replay(self, on_fit: Callable[[int, bool], None]) -> None:
        """Issue the warnings shown before the pair, pass the pair to `on_fit`, then the rest.

        Each warning is issued with its module and a registry of its own: a fit's
        `warnings.catch_warnings` clears every module's registry, so an arm without the memo shows
        the warnings its fit shows, and `warnings` already holds each once per place it was shown.
        """
        for shown in self.warnings[: self.split]:
            shown.issue()
        if self.on_fit is not None:
            on_fit(*self.on_fit)
        for shown in self.warnings[self.split :]:
            shown.issue()


def _module_of(filename: str) -> str:
    """The module whose `__file__` is `filename`, else the name `warn_explicit` would give it."""
    for name, module in list(sys.modules.items()):
        if getattr(module, "__file__", None) == filename:
            return name
    derived = filename or "<unknown>"
    return derived[:-3] if derived[-3:].lower() == ".py" else derived


@contextlib.contextmanager
def showing() -> Generator[list[Shown]]:
    """Record each warning shown while it runs, with its module, and still show it."""
    shown: list[Shown] = []
    previous = warnings.showwarning

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        warning = message if isinstance(message, Warning) else category(message)
        shown.append(Shown(warning, category, filename, lineno, _module_of(filename)))
        previous(message, category, filename, lineno, file, line)

    warnings.showwarning = show  # ty: ignore[invalid-assignment]  (typeshed types it as its own def)
    try:
        yield shown
    finally:
        warnings.showwarning = previous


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
    return [
        np.ascontiguousarray(codes.astype(np.int64)).tobytes(),
        "\x1f".join(str(unique) for unique in uniques).encode(),
    ]


def training_columns(frame: FrameSpec) -> list[str]:
    """The columns a training frame is digested by: the features, the label, `SAMPLE_WEIGHT`."""
    return [*frame.features, frame.label, SAMPLE_WEIGHT]


def frame_digest(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """The sha256 of `frame`'s `columns`, in that order, by name, dtype and values; not its index.

    Floats hash with every NaN as one payload; ints and bools as their bytes; a categorical as its
    categories, whether ordered and its codes; any other column as the codes of each value's
    `type name:repr` and the uniques, which tell each kind of missing value apart.
    """
    parts: list[bytes] = []
    for name in columns:
        column = frame[name]
        parts += [name.encode(), str(column.dtype).encode(), *_column_bytes(column)]
    return _sha(parts)


def _rendered(value: object) -> str | None:
    """A setting's stable text, or None if no text stands for it.

    An estimator is its qualified class name, since `get_params(deep=True)` holds its settings
    under its own names; a list or tuple is its items'; an array is its dtype, shape and the
    sha256 of its bytes; anything else is its repr, unless that holds `UNSTABLE`.
    """
    if hasattr(value, "get_params"):
        kind = type(value)
        return f"<{kind.__module__}.{kind.__qualname__}>"
    if isinstance(value, (list, tuple)):
        items = [_rendered(item) for item in value]
        if any(item is None for item in items):
            return None
        return f"{type(value).__qualname__}({', '.join(cast(list[str], items))})"
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return None
        bytes_digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return f"ndarray({value.dtype.str}, {value.shape}, {bytes_digest})"
    text = repr(value)
    return None if UNSTABLE.search(text) else text


def settings_digest(model: Model, factory: Factory, frame: FrameSpec) -> tuple[str, str | None]:
    """The sha256 of the model's value, the factory's qualified name and its built settings.

    The settings are each leaf of `factory(frame).get_params(deep=True)`, a leaf being a value
    that is not itself an estimator, by name and stable text (`_rendered`). The second value
    names the first leaf no text stands for, else None.
    """
    named = getattr(factory, "__qualname__", None) or type(factory).__qualname__
    module = getattr(factory, "__module__", None) or type(factory).__module__
    params = factory(frame).get_params(deep=True)
    leaves: list[bytes] = []
    for name in sorted(params):
        value = params[name]
        if hasattr(value, "get_params"):
            continue
        text = _rendered(value)
        if text is None:
            return "", name
        leaves.append(f"{name}={text}".encode())
    return _sha([str(model.value).encode(), f"{module}.{named}".encode(), *leaves]), None


def pin_digest() -> str:
    """The sha256 of each `THREADS` variable's name and its value in the environment, if set."""
    return _sha(
        part.encode() for name in sorted(THREADS) for part in (name, repr(os.environ.get(name)))
    )


class FitMemo:
    """The fits of one holdout's arms, by their input's key, with how many it made and shared."""

    def __init__(self, test: pd.DataFrame, frame: FrameSpec, seed: int) -> None:
        """Hold the holdout's test rows, read over `frame`'s features, and its seed."""
        self.test = test
        self.fits = 0
        self.hits = 0
        self._frame = frame
        self._seed = seed
        self._test = frame_digest(test, list(frame.features))
        self._fits: dict[str, tuple[Fit, str]] = {}
        self._training: tuple[pd.DataFrame, str] | None = None
        self._unshared: set[Model] = set()

    def _trained(self, training: pd.DataFrame) -> str:
        """`training`'s digest, kept for the last frame asked, so an arm's models hash it once."""
        if self._training is None or self._training[0] is not training:
            self._training = (training, frame_digest(training, training_columns(self._frame)))
        return self._training[1]

    def key(self, training: pd.DataFrame, model: Model, factory: Factory) -> str:
        """The key of a fit of `model` built by `factory` on `training` against the test rows."""
        settings, unstable = settings_digest(model, factory, self._frame)
        if unstable is not None:
            if model not in self._unshared:
                self._unshared.add(model)
                logger.info(
                    "fit memo unshared holdout=%d model=%s param=%s", self._seed, model, unstable
                )
            return f"unshared-{uuid.uuid4().hex}"
        parts = (self._trained(training), self._test, settings, str(self._seed), pin_digest())
        return _sha(part.encode() for part in parts)

    def fitted(self, key: str, arm: str, fit: Callable[[], Fit]) -> tuple[Fit, str | None]:
        """The fit under `key` and the arm that made it, or `fit()`'s, kept for `arm`, and None."""
        held = self._fits.get(key)
        if held is not None:
            self.hits += 1
            return held
        made = fit()
        made.probabilities.setflags(write=False)
        self._fits[key] = (made, arm)
        self.fits += 1
        return made, None
