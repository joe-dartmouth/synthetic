"""What `bko.evaluate.data` reads of a dataset with no data loaded.

A variant, a frame, field rows and releases, and the context `load` reads them through (ADR
`research/dataset-variants`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol, assert_never

from bko.datasets.fetch import UrlOpener
from bko.datasets.frames import FrameSpec
from bko.datasets.sources import Source
from bko.datasets.synthea_run import SyntheaRun
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.dataset import Dataset
from bko.evaluate.supported import supported_frame
from bko.ontology.auto_tables import (
    AUTO_LEXICAL_CODES_ROWS,
    AUTO_LEXICAL_DIABETES_ROWS,
    AUTO_LOCAL_CODES_ROWS,
    AUTO_LOCAL_DIABETES_ROWS,
    PERMUTED_CODES_ROWS,
    PERMUTED_DIABETES_ROWS,
)
from bko.ontology.catalog import Catalogued
from bko.ontology.code_frames import DIABETES_CODES_FIELD_ROWS
from bko.ontology.frames import (
    DIABETES_FIELD_ROWS,
    DIABETES_FRAME,
    LAB_FIELD_ROWS,
    SYNTHEA_FIELD_ROWS,
    SYNTHEA_FRAME,
)
from bko.ontology.schema import FieldMapping


@dataclass(frozen=True, slots=True)
class Variant:
    """A dataset read as its base's records under other rows or on fewer columns.

    Attributes:
        base: The dataset whose records, split, source name and releases it reads.
        rows: Its field rows; None keeps the base's.
        supported: Whether its records are projected onto the base frame's `supported_frame`.
    """

    base: Dataset
    rows: tuple[FieldMapping, ...] | None = None
    supported: bool = False


VARIANTS: Final[Mapping[Dataset, Variant]] = MappingProxyType(
    {
        Dataset.DIABETES_SUPPORTED: Variant(Dataset.DIABETES, supported=True),
        Dataset.DIABETES_AUTO_LEXICAL: Variant(Dataset.DIABETES, AUTO_LEXICAL_DIABETES_ROWS),
        Dataset.DIABETES_AUTO_LOCAL: Variant(Dataset.DIABETES, AUTO_LOCAL_DIABETES_ROWS),
        Dataset.DIABETES_PERMUTED: Variant(Dataset.DIABETES, PERMUTED_DIABETES_ROWS),
        Dataset.DIABETES_CODES_AUTO_LEXICAL: Variant(
            Dataset.DIABETES_CODES, AUTO_LEXICAL_CODES_ROWS
        ),
        Dataset.DIABETES_CODES_AUTO_LOCAL: Variant(Dataset.DIABETES_CODES, AUTO_LOCAL_CODES_ROWS),
        Dataset.DIABETES_CODES_PERMUTED: Variant(Dataset.DIABETES_CODES, PERMUTED_CODES_ROWS),
    }
)
"""Each variant over its base (ADR `research/dataset-variants`): the supported projection, then
the row-swap variants of E22 (ADR `research/automatic-mapping`)."""

_SUPPORTED_FRAMES: Final[Mapping[Dataset, FrameSpec]] = MappingProxyType(
    {Dataset.DIABETES_SUPPORTED: supported_frame(DIABETES_FRAME, DIABETES_FIELD_ROWS)}
)
"""Each supported variant's one frame, built once so frame identity checks hold."""


def _variants() -> Mapping[Dataset, Variant]:
    """`bko.evaluate.data.VARIANTS` read at call time, so a patch of that name reaches every lookup.

    The import is local because `data` imports this module.
    """
    from bko.evaluate import data  # ruff: ignore[import-outside-top-level]

    return data.VARIANTS


class Reach(Protocol):
    """What `load` reads of a command's context: the evaluate and app contexts both have it."""

    @property
    def open_url(self) -> UrlOpener:
        """The HTTPS opener."""
        ...

    @property
    def uci(self) -> Source:
        """The pinned UCI archive."""
        ...

    @property
    def field_rows(self) -> tuple[FieldMapping, ...]:
        """The field mappings."""
        ...

    @property
    def synthea(self) -> SyntheaRun:
        """The pinned Synthea population's run."""
        ...

    @property
    def synthea_jar(self) -> Source:
        """The jar the pinned Synthea population was generated with."""
        ...

    @property
    def diabetes(self) -> Source:
        """The pinned Diabetes 130 archive."""
        ...

    @property
    def releases(self) -> Mapping[str, Source]:
        """The pinned ontology release for each concept prefix."""
        ...

    @property
    def catalog(self) -> Mapping[str, Catalogued]:
        """The catalogued datasets by name (`bko.ontology.catalog`)."""
        ...


class RecordBuiltFrameError(ValueError):
    """`frame`'s refusal of a dataset whose frame is built from its loaded records."""


def frame(dataset: Dataset) -> FrameSpec:
    """The frame `load` gives `dataset`'s records, read with no data loaded.

    A variant's is read through its `VARIANTS` entry: a supported variant's is its one
    module-level frame, its base's projected (`supported_frame`); a row-swap variant's is its
    base's.

    Raises:
        RecordBuiltFrameError: For `diabetes-codes` and its row-swap variants, the TableShift
            datasets and the catalogued datasets, whose frames are built from their records.
    """
    match dataset:
        case Dataset.UCI:
            return UCI_FRAME
        case Dataset.SYNTHEA:
            return SYNTHEA_FRAME
        case Dataset.DIABETES:
            return DIABETES_FRAME
        case (
            Dataset.DIABETES_SUPPORTED
            | Dataset.DIABETES_AUTO_LEXICAL
            | Dataset.DIABETES_AUTO_LOCAL
            | Dataset.DIABETES_PERMUTED
            | Dataset.DIABETES_CODES_AUTO_LEXICAL
            | Dataset.DIABETES_CODES_AUTO_LOCAL
            | Dataset.DIABETES_CODES_PERMUTED
        ):
            variant = _variants()[dataset]
            return _SUPPORTED_FRAMES[dataset] if variant.supported else frame(variant.base)
        case (
            Dataset.DIABETES_CODES
            | Dataset.TABLESHIFT_ID
            | Dataset.TABLESHIFT_OOD
            | Dataset.SUPPORT2
            | Dataset.ACS
            | Dataset.NHANES
            | Dataset.NHAMCS
            | Dataset.PHYSIONET2012
            | Dataset.CRC_MA
            | Dataset.CRC_TX
            | Dataset.CRC_NATIONAL
        ):
            msg = f"the {dataset} frame is built from its records; load them"
            raise RecordBuiltFrameError(msg)
        case _:
            assert_never(dataset)


def field_rows(dataset: Dataset, context: Reach) -> tuple[FieldMapping, ...]:
    """The field rows `load` gives `dataset`'s data, read with no data loaded.

    UCI's are the context's; Synthea's are `SYNTHEA_FIELD_ROWS`, Diabetes 130's
    `DIABETES_FIELD_ROWS`, `diabetes-codes`' `DIABETES_CODES_FIELD_ROWS` and the TableShift
    datasets' `LAB_FIELD_ROWS`, whatever the context's; a catalogued dataset's are its entry's in
    the context's catalog. A variant's are its own, else its base's.
    """
    match dataset:
        case Dataset.UCI:
            return context.field_rows
        case Dataset.SYNTHEA:
            return SYNTHEA_FIELD_ROWS
        case Dataset.DIABETES:
            return DIABETES_FIELD_ROWS
        case Dataset.DIABETES_CODES:
            return DIABETES_CODES_FIELD_ROWS
        case Dataset.TABLESHIFT_ID | Dataset.TABLESHIFT_OOD:
            return LAB_FIELD_ROWS
        case (
            Dataset.SUPPORT2
            | Dataset.ACS
            | Dataset.NHANES
            | Dataset.NHAMCS
            | Dataset.PHYSIONET2012
            | Dataset.CRC_MA
            | Dataset.CRC_TX
            | Dataset.CRC_NATIONAL
        ):
            return context.catalog[dataset.value].rows
        case (
            Dataset.DIABETES_SUPPORTED
            | Dataset.DIABETES_AUTO_LEXICAL
            | Dataset.DIABETES_AUTO_LOCAL
            | Dataset.DIABETES_PERMUTED
            | Dataset.DIABETES_CODES_AUTO_LEXICAL
            | Dataset.DIABETES_CODES_AUTO_LOCAL
            | Dataset.DIABETES_CODES_PERMUTED
        ):
            variant = _variants()[dataset]
            return field_rows(variant.base, context) if variant.rows is None else variant.rows
        case _:
            assert_never(dataset)


def dataset_releases(dataset: Dataset, context: Reach) -> Mapping[str, Source]:
    """The pinned ontology release for each concept prefix `dataset`'s field rows may name.

    Every dataset reads the context's releases, HP and MONDO; a dataset whose rows name another
    ontology gets its own map here (ADR `research/ontology-mapping-design`). A catalogued dataset
    reads its entry's `releases`, the context's when they are None. A variant reads its base's.
    """
    match dataset:
        case (
            Dataset.UCI
            | Dataset.SYNTHEA
            | Dataset.DIABETES
            | Dataset.DIABETES_CODES
            | Dataset.TABLESHIFT_ID
            | Dataset.TABLESHIFT_OOD
        ):
            return context.releases
        case (
            Dataset.SUPPORT2
            | Dataset.ACS
            | Dataset.NHANES
            | Dataset.NHAMCS
            | Dataset.PHYSIONET2012
            | Dataset.CRC_MA
            | Dataset.CRC_TX
            | Dataset.CRC_NATIONAL
        ):
            return context.catalog[dataset.value].resolved_releases(context.releases)
        case (
            Dataset.DIABETES_SUPPORTED
            | Dataset.DIABETES_AUTO_LEXICAL
            | Dataset.DIABETES_AUTO_LOCAL
            | Dataset.DIABETES_PERMUTED
            | Dataset.DIABETES_CODES_AUTO_LEXICAL
            | Dataset.DIABETES_CODES_AUTO_LOCAL
            | Dataset.DIABETES_CODES_PERMUTED
        ):
            return dataset_releases(_variants()[dataset].base, context)
        case _:
            assert_never(dataset)
