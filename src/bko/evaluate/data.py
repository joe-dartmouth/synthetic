"""The data a named run scores: one `Data` value, chosen by `NamedRun.dataset`, every stage reads.

`score` loads it once (`load`) and hands it to the harness, the BKO arms, the rehearsal and the
candidates file, so each reads the same records, frame, field mappings and digest, and the run's
logs name the frame. ADR `research/uci-evaluation-frame` records why the run, not a flag, chooses
it. The Synthea, Diabetes 130 and `diabetes-groups` frames, their indicators and their field rows
are in `bko.ontology.frames`, and the `diabetes-codes` frame and its rows in
`bko.ontology.code_frames`. The two TableShift datasets hold a published partition's test records
out at every holdout seed (`Data.held`, `held_split`; ADR `research/tableshift-comparison`). A
variant (`VARIANTS`) is a base dataset's records under other field rows or projected onto
`supported_frame`, under its own name (ADR `research/dataset-variants`).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, assert_never

import pandas as pd

from bko.datasets.cells import CellAxes
from bko.datasets.diabetes import load_diabetes
from bko.datasets.fetch import ensure
from bko.datasets.frames import FrameSpec, check_records, digest, digested, log_data
from bko.datasets.sources import Agreement
from bko.datasets.split import Split, fixed, split
from bko.datasets.synthea import ISCHEMIC_HEART_DISEASE, frame_records, load_population
from bko.datasets.synthea_run import check_population, population_dir
from bko.datasets.tableshift import load_tableshift
from bko.datasets.uci import load_uci
from bko.evaluate import data_reach
from bko.evaluate.data_reach import (
    Reach,
    RecordBuiltFrameError,  # ruff: ignore[unused-import]  (re-exported)
    Variant,  # ruff: ignore[unused-import]  (re-exported)
    dataset_releases,  # ruff: ignore[unused-import]  (re-exported)
    field_rows,
    frame,
)
from bko.evaluate.dataset import Dataset, is_catalogued
from bko.ontology.code_frames import (
    diabetes_codes_frame,
)
from bko.ontology.frames import (
    DIABETES_GROUPS_INDICATORS,
    DIABETES_INDICATORS,
    SYNTHEA_ADULTS_FROM,
    SYNTHEA_INDICATORS,
    SYNTHEA_NAME,
)
from bko.ontology.schema import FieldMapping, rows_digest


logger = logging.getLogger("bko.evaluate")


@dataclass(frozen=True, slots=True, eq=False)
class Data:
    """A run's records and what every stage reads about them.

    Attributes:
        records: The complete records, indexed by `record_id`, in `frame`'s columns.
        frame: Their frame.
        field_rows: The field mappings the BKO arms observe cells by.
        name: The dataset's source name; each cell's ontology fragment takes it.
        agreement: The data use agreement the records are held under; None for open data. Every
            Messages arm refuses records whose agreement grants no permission to send them.
        digest: The sha256 of `records` as `digest` renders them, computed from them when the
            value is made, which the candidates file's header names; with `held`, the sha256
            of that text followed by a `held=` line of the sorted held ids (`held_digest`).
        held: The record ids every holdout holds out, a published partition's test split; None
            splits each holdout by its seed (`bko.datasets.split.split`).
    """

    records: pd.DataFrame
    frame: FrameSpec
    field_rows: tuple[FieldMapping, ...]
    name: str
    agreement: Agreement | None
    held: frozenset[int] | None = None
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Compute `digest` from `records` and `held`, so they never disagree."""
        found = digest(self.records) if self.held is None else held_digest(self.records, self.held)
        object.__setattr__(self, "digest", found)


def held_digest(records: pd.DataFrame, held: frozenset[int]) -> str:
    """The sha256 of `records` as `digested` renders them, then `held=` and the sorted held ids.

    Two runs whose records agree but whose held test splits differ get different digests.
    """
    ids = ",".join(str(record) for record in sorted(held))
    return hashlib.sha256(f"{digested(records)[0]}held={ids}\n".encode()).hexdigest()


def held_split(data: Data, seed: int) -> Split:
    """Holdout `seed`'s split of `data`'s records under its frame's cell axes.

    `bko.datasets.split.split` when `data.held` is None, else `bko.datasets.split.fixed`, the
    same test records at every seed.

    Raises:
        ContractError: As `fixed`, if a held id is not among the records.
    """
    return records_split(data.records, held=data.held, seed=seed, axes=data.frame.cell_axes)


def records_split(
    records: pd.DataFrame, *, held: frozenset[int] | None, seed: int, axes: CellAxes
) -> Split:
    """`held_split` of bare records: `split` when `held` is None, else `fixed`.

    Raises:
        ContractError: As `fixed`.
    """
    if held is None:
        return split(records, seed=seed, axes=axes)
    return fixed(records, held=held, seed=seed)


def load(dataset: Dataset, data_dir: Path, context: Reach) -> Data:
    """Load `dataset` from `data_dir`, fetching a pinned archive the data root lacks.

    UCI's records are read from UCI Heart Disease. Synthea's are the pinned population's, checked
    against its `run.json` with no Java and never generated (`make synthea` generates it), kept
    from `SYNTHEA_ADULTS_FROM`. Diabetes 130's are `bko.datasets.diabetes.load_diabetes`'s over
    `DIABETES_INDICATORS`, checked against `DIABETES_FRAME`
    (`bko.datasets.frames.check_records`); `diabetes-groups`' are the same over
    `DIABETES_GROUPS_INDICATORS` and `DIABETES_GROUPS_FRAME`. `diabetes-codes`' are the same
    cohort with the diagnosis codes in place of the indicators, checked against
    `diabetes_codes_frame` of themselves. The TableShift datasets' are
    `bko.datasets.tableshift.load_tableshift`'s training split and in-domain or out-of-domain test
    split, the test split held, checked against the `tableshift` frame of every kept row. A
    catalogued dataset's are its context catalog entry's (`bko.ontology.catalog.Catalogued.read`):
    each source ensured, the records loaded, their frame built from them and checked. A
    variant's are its base's, its rows swapped or its records projected onto its frame, under its
    base's source name. Each takes `field_rows(dataset, context)`, and a fetched source's data
    carries the source's agreement.
    Logs one `data` line naming the dataset, its frame, its record count, its digest (the
    records' sha256, with the held ids when there are some: `Data.digest`) and its agreement:
    `none` for open data, else the agreement's name quoted; a variant logs its own line alone,
    and a row-swap variant then one `mapping` line naming it, its row count and its rows' sha256
    (`bko.ontology.schema.rows_digest`).

    Raises:
        DatasetError: As `bko.datasets.fetch.ensure`, `bko.datasets.uci.load_uci` and
            `bko.datasets.diabetes.load_diabetes` and `bko.datasets.tableshift.load_tableshift`,
            as `check_records`, or as
            `bko.datasets.synthea_run.check_population` and
            `bko.datasets.synthea.load_population`.
        OSError: If the data root cannot be written.
    """
    data = _read(dataset, data_dir, context)
    log_data(
        logger,
        dataset=dataset,
        frame=data.frame,
        records=len(data.records),
        records_digest=data.digest,
        agreement=data.agreement,
    )
    variant = data_reach.VARIANTS.get(dataset)
    if variant is not None and variant.rows is not None:
        logger.info(
            "mapping dataset=%s rows=%d sha256=%s",
            dataset,
            len(data.field_rows),
            rows_digest(data.field_rows),
        )
    return data


_INDICATORS: Final[Mapping[Dataset, Mapping[str, tuple[str, ...]]]] = MappingProxyType(
    {
        Dataset.DIABETES: DIABETES_INDICATORS,
        Dataset.DIABETES_GROUPS: DIABETES_GROUPS_INDICATORS,
    }
)
"""The indicators `load_diabetes` builds for each dataset that `_read` loads with some."""


def _read(dataset: Dataset, data_dir: Path, context: Reach) -> Data:
    """`load`'s data, logging no line.

    Raises:
        DatasetError: As `load`.
        OSError: As `load`.
    """
    rows = field_rows(dataset, context)
    if is_catalogued(dataset):
        entry = context.catalog[dataset.value]
        records, spec = entry.read(data_dir, open_url=context.open_url)
        return Data(records, spec, rows, entry.name, entry.agreement)
    match dataset:
        case Dataset.UCI:
            ensure(context.uci, data_dir, open_url=context.open_url)
            records = load_uci(data_dir, source=context.uci)
            data = Data(records, frame(dataset), rows, context.uci.name, context.uci.agreement)
        case Dataset.SYNTHEA:
            run = context.synthea
            directory = population_dir(run, data_dir, context.synthea_jar)
            check_population(directory, run, context.synthea_jar)
            population = load_population(directory, snapshot_date=run.snapshot_date)
            records = frame_records(
                population,
                label=ISCHEMIC_HEART_DISEASE,
                indicators=SYNTHEA_INDICATORS,
                adults_from=SYNTHEA_ADULTS_FROM,
            )
            data = Data(records, frame(dataset), rows, SYNTHEA_NAME, None)
        case Dataset.DIABETES | Dataset.DIABETES_GROUPS:
            source = context.diabetes
            ensure(source, data_dir, open_url=context.open_url)
            records = load_diabetes(data_dir, indicators=_INDICATORS[dataset], source=source)
            check_records(records, frame(dataset))
            data = Data(records, frame(dataset), rows, source.name, source.agreement)
        case Dataset.DIABETES_CODES:
            source = context.diabetes
            ensure(source, data_dir, open_url=context.open_url)
            records = load_diabetes(data_dir, indicators={}, diagnoses=True, source=source)
            spec = diabetes_codes_frame(records)
            # The diagnosis codebook is built from these records, and `load_diabetes` has checked
            # each token against `DIAGNOSIS_PATTERN`, so this check cannot fail on a diag column.
            check_records(records, spec)
            data = Data(records, spec, rows, source.name, source.agreement)
        case Dataset.TABLESHIFT_ID | Dataset.TABLESHIFT_OOD:
            source = context.diabetes
            ensure(source, data_dir, open_url=context.open_url)
            domain = "id" if dataset is Dataset.TABLESHIFT_ID else "ood"
            records, held, spec = load_tableshift(data_dir, source=source, domain=domain)
            check_records(records, spec)
            data = Data(records, spec, rows, source.name, source.agreement, held=held)
        case (
            Dataset.DIABETES_SUPPORTED
            | Dataset.DIABETES_AUTO_LEXICAL
            | Dataset.DIABETES_AUTO_LOCAL
            | Dataset.DIABETES_PERMUTED
            | Dataset.DIABETES_CODES_AUTO_LEXICAL
            | Dataset.DIABETES_CODES_AUTO_LOCAL
            | Dataset.DIABETES_CODES_PERMUTED
        ):
            data = _read_variant(dataset, rows, data_dir, context)
        case _:
            assert_never(dataset)
    return data


def _read_variant(
    dataset: Dataset, rows: tuple[FieldMapping, ...], data_dir: Path, context: Reach
) -> Data:
    """A variant's data: its base's, under `rows`, projected onto its frame when supported.

    Raises:
        DatasetError: As `load` of its base.
        OSError: As `load`.
    """
    variant = data_reach.VARIANTS[dataset]
    data = _read(variant.base, data_dir, context)
    spec = frame(dataset) if variant.supported else data.frame
    records = data.records[list(spec.columns)] if variant.supported else data.records
    return Data(records, spec, rows, data.name, data.agreement, held=data.held)
