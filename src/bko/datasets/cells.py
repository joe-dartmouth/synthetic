"""The subgroup-label cells, and which hold too few records.

RESEARCH section 2 sets the rule: a cell is underrepresented when it holds fewer than 20 training
records. A cell is a value of each of two axes and a label; `CellAxes` names the axes, and
`person_axes` gives every existing frame's, an age band by a sex. Every cell of the grid is
reported, those with no record included, because an empty cell is the most underrepresented of
all. The functions read any frame holding the axes' integer fields and `target` (0 or 1), so a
Synthea population shaped that way is counted the same way. ADR `research/uci-evaluation-frame`
records why the bands split at 55.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd

from bko.datasets.errors import ContractError


def init_arguments(instance: object) -> tuple[object, ...]:
    """A dataclass instance's constructor arguments in field order, each read-only mapping a dict.

    A `MappingProxyType` does not pickle, so a frozen dataclass that snapshots its mappings
    pickles as these arguments and is rebuilt, and checked again, through its constructor.
    """
    return tuple(
        _plain(getattr(instance, field.name))
        for field in fields(instance)  # ty: ignore[invalid-argument-type]
        if field.init
    )


def _plain(value: object) -> object:
    """`value` with each `MappingProxyType` in it, nested ones included, a dict."""
    if isinstance(value, MappingProxyType):
        return {key: _plain(item) for key, item in value.items()}
    return value


LABEL: Final = "target"
"""The binary label column: 1 where the condition is present."""

LABEL_CODES: Final = frozenset({0, 1})
"""The `LABEL` codes: 0 where the condition is absent, 1 where it is present."""

LABEL_MEANINGS: Final[Mapping[int, str]] = {
    0: "< 50% diameter narrowing",
    1: "> 50% diameter narrowing",
}
"""Each `LABEL` code's meaning on UCI Heart Disease, from `num` in `heart-disease.names`."""

SEXES: Final[Mapping[int, str]] = {0: "female", 1: "male"}
"""The `sex` codes and their labels."""

UNDERREPRESENTED_BELOW: Final = 20
"""RESEARCH section 2: a cell with fewer training records than this is underrepresented."""

AGE_BAND_EDGES: Final = (55,)
"""Each edge starts a band, so `(55,)` gives the bands `<55` and `>=55`."""

CELL_COLUMNS: Final = ("age_band", "sex", LABEL)
"""The columns that name a person frame's cell; any frame's are its `CellAxes.columns`."""

COUNT_COLUMNS: Final = (*CELL_COLUMNS, "count", "underrepresented")
"""The columns of `cell_counts` for a person frame; any frame's are its axes' columns, then
`count` and `underrepresented`."""


def age_band_labels(edges: Sequence[int]) -> tuple[str, ...]:
    """Return the band labels for `edges`, youngest first: `<a`, then `a-b`, then `>=z`.

    Args:
        edges: Strictly increasing band starts.

    Returns:
        One label per band; a middle band `[a, c)` is labelled `a-(c-1)`.

    Raises:
        ValueError: If `edges` is empty or not strictly increasing.
    """
    if not edges or list(edges) != sorted(set(edges)):
        msg = f"age band edges must be non-empty and strictly increasing, not {tuple(edges)}"
        raise ValueError(msg)
    middle = [f"{low}-{high - 1}" for low, high in itertools.pairwise(edges)]
    return (f"<{edges[0]}", *middle, f">={edges[-1]}")


@dataclass(frozen=True, slots=True)
class BandedAxis:
    """A cell axis that bands a numeric field at its edges.

    Attributes:
        field: The record field the axis reads.
        name: The cell column the axis writes.
        edges: Strictly increasing band starts (`age_band_labels`).
    """

    field: str
    name: str
    edges: tuple[int, ...]

    def __post_init__(self) -> None:
        """Snapshot `edges` as a tuple and refuse edges that are empty or do not increase.

        Raises:
            ValueError: If `edges` is empty or not strictly increasing (`age_band_labels`).
        """
        object.__setattr__(self, "edges", tuple(self.edges))
        age_band_labels(self.edges)

    @property
    def labels(self) -> tuple[str, ...]:
        """The band labels, lowest first."""
        return age_band_labels(self.edges)

    def _label(self, frame: pd.DataFrame) -> np.ndarray:
        """Each row's band label, refusing a value that is missing or not finite.

        Raises:
            ContractError: If a value is missing or not finite.
        """
        values = frame[self.field].to_numpy(dtype="float64")
        _refuse_first(frame, self.field, ~np.isfinite(values), "a finite number")
        labels = np.asarray(self.labels)
        return labels[np.searchsorted(np.asarray(self.edges), values, side="right")]


@dataclass(frozen=True, slots=True)
class CodedAxis:
    """A cell axis that reads a coded field's meanings.

    Attributes:
        field: The record field the axis reads.
        name: The cell column the axis writes.
        codes: Each code and the label its cells carry.
    """

    field: str
    name: str
    codes: Mapping[int, str]

    def __post_init__(self) -> None:
        """Snapshot `codes` read-only and refuse codes no cell key can carry.

        Raises:
            ValueError: If `codes` is empty, or a label is empty or repeated, or holds `/`, `,`
                or whitespace.
        """
        object.__setattr__(self, "codes", MappingProxyType(dict(self.codes)))
        if not self.codes:
            msg = f"axis {self.name} has no codes"
            raise ValueError(msg)
        labels = list(self.codes.values())
        for text in labels:
            if not text or any(c in "/," or c.isspace() for c in text):
                msg = f"axis {self.name}: label {text!r} is empty or holds '/', ',' or whitespace"
                raise ValueError(msg)
        if len(set(labels)) != len(labels):
            msg = f"axis {self.name}: labels {labels} repeat"
            raise ValueError(msg)

    def __reduce__(self) -> tuple[type[CodedAxis], tuple[object, ...]]:
        """Pickle as the constructor's arguments, `codes` a plain dict, so it crosses processes."""
        return (CodedAxis, init_arguments(self))

    def __hash__(self) -> int:
        """A hash consistent with `==`, which compares `codes` whatever their order."""
        return hash((self.field, self.name, frozenset(self.codes.items())))

    def code(self, label: str) -> int:
        """The code whose label is `label`, a cell key's part.

        Raises:
            KeyError: If no code carries `label`; the message names the axis and its labels.
        """
        for code, text in self.codes.items():
            if text == label:
                return code
        msg = f"axis {self.name} has no label {label!r} among {self.labels}"
        raise KeyError(msg)

    @property
    def labels(self) -> tuple[str, ...]:
        """The labels, in codebook order."""
        return tuple(self.codes.values())

    def _label(self, frame: pd.DataFrame) -> np.ndarray:
        """Each row's label, refusing a value outside `codes`.

        Raises:
            ContractError: If a value is outside `codes`.
        """
        codes = list(self.codes)
        _refuse_first(frame, self.field, ~frame[self.field].isin(codes).to_numpy(), f"in {codes}")
        return frame[self.field].map(dict(self.codes)).to_numpy()


type Axis = BandedAxis | CodedAxis
"""A cell axis: a banded numeric field or a coded one."""


@dataclass(frozen=True, slots=True)
class CellAxes:
    """The two axes a frame's cells cross, before the label.

    Attributes:
        first: The first axis, banded or coded.
        second: The second axis, coded.
    """

    first: Axis
    second: CodedAxis

    def __post_init__(self) -> None:
        """Refuse a second axis that is not coded: an added row takes its code from the cell.

        Raises:
            TypeError: If `second` is not a `CodedAxis`.
        """
        if not isinstance(self.second, CodedAxis):
            msg = f"second axis {self.second.name} is not coded"
            raise TypeError(msg)

    @property
    def columns(self) -> tuple[str, str, str]:
        """The columns that name a cell: each axis's name, then `LABEL`."""
        return (self.first.name, self.second.name, LABEL)

    @property
    def fields(self) -> tuple[str, str]:
        """The record fields the axes read."""
        return (self.first.field, self.second.field)

    def grid(self, label_codes: Sequence[int]) -> tuple[tuple[str, str, int], ...]:
        """Every cell key, first axis outermost, then the second, then `label_codes` in order."""
        return tuple(
            itertools.product(self.first.labels, self.second.labels, (int(y) for y in label_codes))
        )


def person_axes(edges: Sequence[int]) -> CellAxes:
    """The person cell axes: an age band at `edges` by a sex with `SEXES`' labels."""
    return CellAxes(BandedAxis("age", "age_band", tuple(edges)), CodedAxis("sex", "sex", SEXES))


def cell_keys(frame: pd.DataFrame, *, axes: CellAxes) -> pd.DataFrame:
    """Return each row's cell, on the same index: each axis's label, then `target` as 0/1.

    Args:
        frame: Records holding the axes' fields and `target`.
        axes: The cell axes.

    Returns:
        A frame with `axes.columns`.

    Raises:
        ContractError: If a banded value is missing or not finite, or a coded or `target` value
            is outside its codes; the first axis is checked, then the second, then the label.
    """
    first = axes.first._label(frame)
    second = axes.second._label(frame)
    codes = sorted(LABEL_CODES)
    _refuse_first(frame, LABEL, ~frame[LABEL].isin(codes).to_numpy(), f"in {codes}")
    return pd.DataFrame(
        {
            axes.first.name: first,
            axes.second.name: second,
            LABEL: frame[LABEL].astype("int64"),
        },
        index=frame.index,
    )


def _refuse_first(frame: pd.DataFrame, column: str, bad: np.ndarray, expected: str) -> None:
    """Raise `ContractError` naming the first row where `bad` holds, if there is one."""
    if bad.any():
        position = int(np.flatnonzero(bad)[0])
        record, value = frame.index[position], frame[column].iloc[position]
        msg = f"{column} of record {record} is {value}, not {expected}"
        raise ContractError(msg)


def cell_counts(
    frame: pd.DataFrame,
    *,
    axes: CellAxes,
    below: int = UNDERREPRESENTED_BELOW,
) -> pd.DataFrame:
    """Count the records in every cell of the grid, empty cells included.

    Args:
        frame: Records holding the axes' fields and `target`.
        axes: The cell axes.
        below: A cell with fewer records than this is underrepresented.

    Returns:
        One row per cell in grid order (first axis, then second, then 0 before 1), with the
        axes' columns, `count` and `underrepresented`.
    """
    columns = list(axes.columns)
    grid = pd.MultiIndex.from_tuples(axes.grid(sorted(LABEL_CODES)), names=columns)
    sizes = cell_keys(frame, axes=axes).groupby(columns).size()
    counts = sizes.reindex(grid, fill_value=0).rename("count").reset_index()
    counts["underrepresented"] = counts["count"] < below
    return counts


def counts_by_cell(frame: pd.DataFrame, *, axes: CellAxes) -> dict[tuple[str | int, ...], int]:
    """Each cell's record count, keyed by the axes' labels and the label, in grid order.

    A key is a cell key as `bko.gaps.observe.Cell` types it: two strings and an int label.

    Args:
        frame: Records holding the axes' fields and `target`.
        axes: The cell axes.
    """
    table = cell_counts(frame, axes=axes)
    first, second, label = (table[column] for column in axes.columns)
    return {
        (str(a), str(b), int(y)): int(n)
        for a, b, y, n in zip(first, second, label, table["count"], strict=True)
    }
