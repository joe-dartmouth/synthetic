"""What the stages read of an evaluation frame: one `FrameSpec` per dataset.

A frame's records have its `features` and its label, each a number. Generation, evaluation and
validation require a frame, and the baselines read it from their request, which defaults to UCI's
(`bko.datasets.uci.UCI_FRAME`), so another dataset runs through them without editing them. A
frame's cells cross its `cell_axes` with the label (`bko.datasets.cells`): an age band at its band
edges by a sex (ADR `research/uci-evaluation-frame` records why), unless the frame names its own
`axes`, which `require_person` refuses for a reader that reads person cells only.
`check_records` refuses records whose columns or codes a frame does not hold. Beside the standard
library it imports `bko.datasets.cells` (`LABEL`, `LABEL_CODES`, `SEXES`, `BandedAxis`,
`CellAxes`, `person_axes`), which loads pandas, and `bko.datasets.errors` (`ContractError`).
`digest` hashes a frame's records and `log_data` logs the one `data` line that names them.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from bko.datasets.cells import LABEL, LABEL_CODES, SEXES, BandedAxis, CellAxes, person_axes
from bko.datasets.errors import ContractError


if TYPE_CHECKING:
    import logging

    import pandas as pd

    from bko.datasets.sources import Agreement


SAMPLE_WEIGHT: Final = "sample_weight"
"""The column a training set holds each row's sample weight in, which no frame may name."""


@dataclass(frozen=True, slots=True)
class RangeConstraint:
    """The plausible values of a numeric field, both bounds inclusive.

    Attributes:
        field: A numeric field of the frame.
        unit: The UCUM unit.
        low: The lowest plausible value.
        high: The highest plausible value.
        source: Where the bounds come from.
        limits: What the bounds do not guarantee.
    """

    field: str
    unit: str
    low: float
    high: float
    source: str
    limits: str


@dataclass(frozen=True, slots=True, eq=False)
class FrameSpec:
    """A dataset's columns, codes, ranges, precision, label and cell axes.

    A cell crosses the frame's `cell_axes` with the label (`bko.datasets.cells`), and every frame
    has `LABEL` with `LABEL_CODES`. Without `axes` the cells are an age band at `edges` by a sex,
    so the frame has a numeric `age` and a categorical `sex` with `SEXES`' meanings (ADR
    `research/uci-evaluation-frame`); with `axes` they are its two axes and `edges` is `()`.
    Frames compare by identity, and their mappings are read-only copies, so a stage can cache
    what it derives from one.

    Attributes:
        name: The frame's name, as reports write it.
        features: The predictors, in column order.
        numeric: The measured features; each has exactly one range.
        fractional: The numeric features that may hold a fraction; every other field is whole.
        fraction_digits: The decimal places a fractional value has, which added values keep.
        categorical: The coded features; each one's codes are in `codebook`.
        codebook: Each coded feature's codes and meanings.
        descriptions: What each column records, the label included.
        ranges: One plausible range per numeric feature.
        label_codes: The label's codes, ascending.
        label_meanings: Each label code's meaning.
        edges: The age band starts (`bko.datasets.cells.age_band_labels`), or `()` with `axes`.
        study: What the records are synthesized for, as the system prompt's opening names it
            after "a study of".
        cohort: Who one record is, as the opening names it after "Each record is one".
        label: The binary label column.
        axes: The frame's own cell axes, or `None` for the person axes at `edges`.
    """

    name: str
    features: tuple[str, ...]
    numeric: tuple[str, ...]
    fractional: tuple[str, ...]
    fraction_digits: int
    categorical: tuple[str, ...]
    codebook: Mapping[str, Mapping[int, str]]
    descriptions: Mapping[str, str]
    ranges: tuple[RangeConstraint, ...]
    label_codes: tuple[int, ...]
    label_meanings: Mapping[int, str]
    edges: tuple[int, ...]
    study: str
    cohort: str
    label: str = LABEL
    axes: CellAxes | None = None

    def __post_init__(self) -> None:
        """Snapshot the mappings read-only, then refuse values that contradict each other.

        The snapshot copies `codebook`, each of its code maps, `descriptions` and
        `label_meanings`, so a cache keyed by the frame cannot go stale.

        Raises:
            ValueError: If the frame breaks the cell machinery's fixed shape or its own
                consistency. Shape: the label is not `LABEL` or its codes are not `LABEL_CODES`;
                without `axes`, `age` is not numeric, `sex` is not categorical with `SEXES`'
                meanings or the edges are not strictly increasing; with `axes`, any rule of
                `_check_axes`. Consistency: a column is `SAMPLE_WEIGHT`; the label is a feature;
                a numeric or categorical field is not a feature; a field is both, or a feature
                neither; a fractional field is not numeric; a categorical field has no codes; a
                numeric field has other than one range, or a range names another field or runs
                from above its high; a column has no description.
        """
        codebook = {name: MappingProxyType(dict(codes)) for name, codes in self.codebook.items()}
        object.__setattr__(self, "codebook", MappingProxyType(codebook))
        object.__setattr__(self, "descriptions", MappingProxyType(dict(self.descriptions)))
        object.__setattr__(self, "label_meanings", MappingProxyType(dict(self.label_meanings)))
        self._check_shape()
        self._check_fields()
        self._check_ranges()
        for name in self.columns:
            if name not in self.descriptions:
                self._refuse(f"column {name} has no description")
        if self.axes is not None:
            self._check_axes(self.axes)
        elif not self.edges or any(low >= high for low, high in pairwise(self.edges)):
            self._refuse(f"edges {self.edges} are not strictly increasing")

    def _check_axes(self, axes: CellAxes) -> None:
        """Refuse own axes the frame cannot hold: edges beside them, or a field it lacks.

        `edges` must be `()`; each axis field a feature, a banded one numeric, a coded one
        categorical with the axis's codes; the two axes read different fields (one field twice
        leaves a diagonal grid); and the two axis names distinct and not `LABEL`. `BandedAxis`
        refuses its own edges and `CellAxes` a second axis that is not coded.
        """
        if self.edges:
            self._refuse(f"it names its own axes, so its edges {self.edges} must be ()")
        for axis in (axes.first, axes.second):
            if axis.field not in self.features:
                self._refuse(f"axis field {axis.field} is not a feature")
            if isinstance(axis, BandedAxis):
                if axis.field not in self.numeric:
                    self._refuse(f"banded axis field {axis.field} is not numeric")
            elif axis.field not in self.categorical:
                self._refuse(f"coded axis field {axis.field} is not categorical")
            elif dict(self.codebook[axis.field]) != dict(axis.codes):
                self._refuse(f"axis {axis.name} codes are not field {axis.field}'s codes")
        if axes.first.field == axes.second.field:
            self._refuse(
                f"axes {axes.first.name} and {axes.second.name} read the same field "
                f"{axes.first.field}"
            )
        names = (axes.first.name, axes.second.name)
        if names[0] == names[1] or LABEL in names:
            self._refuse(f"axis names {names} repeat or name {LABEL}")

    def _refuse(self, problem: str) -> None:
        msg = f"frame {self.name}: {problem}"
        raise ValueError(msg)

    def _check_shape(self) -> None:
        if self.label != LABEL:
            self._refuse(f"label {self.label} is not {LABEL}")
        if self.label in self.features:
            self._refuse(f"label {self.label} is listed as a feature")
        codes = tuple(sorted(LABEL_CODES))
        if self.label_codes != codes:
            self._refuse(f"label codes {self.label_codes} are not {codes}")

    def _check_fields(self) -> None:
        if SAMPLE_WEIGHT in self.columns:
            self._refuse(f"column {SAMPLE_WEIGHT} is reserved for sample weights")
        for kind, names in (("numeric", self.numeric), ("categorical", self.categorical)):
            for name in names:
                if name not in self.features:
                    self._refuse(f"{kind} field {name} is not a feature")
        for name in self.features:
            if name in self.numeric and name in self.categorical:
                self._refuse(f"field {name} is both numeric and categorical")
            if name not in self.numeric and name not in self.categorical:
                self._refuse(f"feature {name} is neither numeric nor categorical")
        if self.axes is None and "age" not in self.numeric:
            self._refuse("cell field age is not numeric")
        if self.axes is None and "sex" not in self.categorical:
            self._refuse("cell field sex is not categorical")
        for name in self.fractional:
            if name not in self.numeric:
                self._refuse(f"fractional field {name} is not numeric")
        for name in self.categorical:
            if name not in self.codebook:
                self._refuse(f"categorical field {name} has no codes")
        if self.axes is None and dict(self.codebook["sex"]) != dict(SEXES):
            self._refuse(f"sex codes {dict(self.codebook['sex'])} are not {dict(SEXES)}")

    def _check_ranges(self) -> None:
        counts = Counter(bound.field for bound in self.ranges)
        for name in self.numeric:
            if counts[name] != 1:
                self._refuse(f"numeric field {name} has {counts[name]} ranges, not 1")
        for bound in self.ranges:
            if bound.field not in self.numeric:
                self._refuse(f"range field {bound.field} is not numeric")
            if bound.low > bound.high:
                self._refuse(f"range of {bound.field} runs from {bound.low:g} to {bound.high:g}")

    def __reduce__(self) -> tuple[type[FrameSpec], tuple[object, ...]]:
        """Pickle as the constructor's arguments, each mapping a plain dict, to cross processes.

        The copy is rebuilt through the constructor, so it is checked and snapshotted again.
        """
        return (
            FrameSpec,
            (
                self.name,
                self.features,
                self.numeric,
                self.fractional,
                self.fraction_digits,
                self.categorical,
                {name: dict(codes) for name, codes in self.codebook.items()},
                dict(self.descriptions),
                self.ranges,
                self.label_codes,
                dict(self.label_meanings),
                self.edges,
                self.study,
                self.cohort,
                self.label,
                self.axes,
            ),
        )

    @property
    def columns(self) -> tuple[str, ...]:
        """The features, then the label: the columns of a training split and of added rows."""
        return (*self.features, self.label)

    @property
    def cell_axes(self) -> CellAxes:
        """The axes the frame's cells cross: its own `axes`, else an age band at `edges` by sex."""
        return _person_axes(self.edges) if self.axes is None else self.axes

    @property
    def dtypes(self) -> Mapping[str, str]:
        """Each column's dtype: fractional fields as float64, every other column as int64."""
        return MappingProxyType(
            {name: "float64" if name in self.fractional else "int64" for name in self.columns}
        )


@cache
def _person_axes(edges: tuple[int, ...]) -> CellAxes:
    """`person_axes(edges)`, built once per edges, since a draw reads a frame's axes per field."""
    return person_axes(edges)


def require_person(frame: FrameSpec, reader: str) -> None:
    """Refuse a frame that names its own axes, for a reader that reads person cells only.

    Args:
        frame: The frame the reader was given.
        reader: What reads it, as the refusal names it.

    Raises:
        ContractError: If `frame.axes` is set, naming `reader` and the frame's two axis names.
    """
    if frame.axes is not None:
        first, second = frame.axes.first.name, frame.axes.second.name
        msg = (
            f"{reader} reads person cells only, an age band by a sex, but frame {frame.name}'s "
            f"cells are {first} by {second}"
        )
        raise ContractError(msg)


def check_records(records: pd.DataFrame, frame: FrameSpec) -> None:
    """Refuse records whose columns are not `frame`'s or whose codes its codebook lacks.

    Raises:
        ContractError: If the columns differ from `frame.columns`, in order, naming the missing,
            the extra and the first misplaced column, or a coded column or the label holds a code
            its codebook does not.
    """
    found = tuple(records.columns)
    if found != frame.columns:
        missing = [name for name in frame.columns if name not in found]
        extra = [name for name in found if name not in frame.columns]
        shared = [name for name in found if name in frame.columns]
        expected = [name for name in frame.columns if name in found]
        misplaced = next(
            (ours for ours, theirs in zip(shared, expected, strict=True) if ours != theirs), None
        )
        msg = (
            f"the records' columns are not frame {frame.name}'s columns in order: missing "
            f"{missing}, extra {extra}, first out of order {misplaced!r}"
        )
        raise ContractError(msg)
    coded = {**frame.codebook, frame.label: frame.label_meanings}
    for name, codes in coded.items():
        stray = sorted(set(records[name].unique().tolist()) - set(codes))
        if stray:
            msg = f"{name} holds codes {stray} that frame {frame.name}'s codebook lacks"
            raise ContractError(msg)


def digest(records: pd.DataFrame) -> str:
    """The sha256 of `records` as CSV with newline line ends (`to_csv(lineterminator=...)`).

    `bko.evaluate.data.Data.digest` and each arm's `arm` log line (`bko.evaluate.run`) hash a
    frame this way.
    """
    return digested(records)[1]


def digested(records: pd.DataFrame) -> tuple[str, str]:
    """The CSV text `digest` hashes, and its sha256, from one rendering of `records`."""
    text = records.to_csv(lineterminator="\n")
    return text, hashlib.sha256(text.encode()).hexdigest()


def log_data(
    log: logging.Logger,
    *,
    dataset: str,
    frame: FrameSpec,
    records: int,
    records_digest: str,
    agreement: Agreement | None,
) -> None:
    """Log one `data` line: the dataset, its frame, its record count, digest and agreement.

    The agreement reads `none` for open data, else the agreement's name quoted.
    """
    log.info(
        "data dataset=%s frame=%s records=%d digest=%s agreement=%s",
        dataset,
        frame.name,
        records,
        records_digest,
        "none" if agreement is None else json.dumps(agreement.name),
    )
