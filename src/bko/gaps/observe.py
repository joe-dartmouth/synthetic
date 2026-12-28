"""A dataset as BKO fragments: one prior per mapped concept its records show, at its share.

The fragment is about the ontology fragments' one individual, `INDIVIDUAL`, read as a record drawn
at random, so a concept's prior is the share of records that show it. A concept no record shows
gets no S-node, since instantiation reads structure and a prior of 0 would still ground it. A
dataset is observed whole, for population-level grounding, and in each cell of its grid, for the
per-subgroup and frequency-aware definitions of ADR `research/bko-formal-gap-definition`; a cell no
record falls in is observed with no record. On request, `conditional_fragment` adds each mapped
`is_a` pair's conditional share beside the priors; `dataset_fragment` holds none. ADR
`research/dataset-fragment-encoding` records the encoding.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd

from bko.bkb.structure import BKB
from bko.datasets.cells import (
    LABEL,
    LABEL_CODES,
    CellAxes,
    cell_counts,
    cell_keys,
    person_axes,
)
from bko.datasets.synthea import SYNTHEA_AGE_BAND_EDGES, Population, subjects
from bko.gaps.errors import GapError
from bko.ontology.fragments import INDIVIDUAL
from bko.ontology.schema import CodeMapping, FieldMapping, shown


type Cell = tuple[str | int, ...]
"""A cell's key, its columns in grid order: `("<55", "female", 1)` on UCI Heart Disease and
`("60-69", "male")` on Synthea, whose cells carry no label."""


type Several = tuple[tuple[str, ...], str]
"""A broad concept after the sorted tuple of its narrow ones: what an `AnyNarrow` is counted for."""


class AnyNarrow(NamedTuple):
    """The records showing any of a broad concept's narrow ones, each counted once.

    Attributes:
        both: Those that also show the broad concept.
        held: All of them.
    """

    both: int
    held: int


@dataclass(frozen=True, slots=True, eq=False)
class Observed:
    """How many of a dataset's records show each concept its rows map.

    Attributes:
        name: The dataset's source name, which its fragment and fusion source take.
        records: How many records were read; 0 for a cell no record falls in.
        holders: Each mapped concept, in sorted order, with how many records show it; a read-only
            copy of the mapping given.
        both: Each `(narrow, broad)` pair asked for, with how many records show both concepts;
            empty unless pairs were asked for, and a read-only copy of the mapping given.
        several: Each broad concept asked for with its narrow ones, and its `AnyNarrow`; empty
            unless asked for, and a read-only copy of the mapping given.

    Raises:
        GapError: If a pair in `both` names a concept `holders` lacks, or counts more records
            than show either of its concepts; or an entry of `several` likewise.
    """

    name: str
    records: int
    holders: Mapping[str, int]
    both: Mapping[tuple[str, str], int] = field(default_factory=dict)
    several: Mapping[Several, AnyNarrow] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "holders", MappingProxyType(dict(self.holders)))
        object.__setattr__(self, "both", MappingProxyType(dict(self.both)))
        object.__setattr__(self, "several", MappingProxyType(dict(self.several)))
        pairs = (*self.both, *_member_pairs(self.several))
        absent = sorted({concept for pair in pairs for concept in pair} - self.holders.keys())
        if absent:
            msg = f"{self.name}'s pairs name concepts it holds no count for: {', '.join(absent)}"
            raise GapError(msg)
        counts = [
            (f"{narrow} and {broad}", count, min(self.holders[narrow], self.holders[broad]))
            for (narrow, broad), count in self.both.items()
        ]
        counts += [
            (f"{broad} and any of {', '.join(given)}", both, min(held, self.holders[broad]))
            for (given, broad), (both, held) in self.several.items()
        ]
        for concepts, count, most in counts:
            if count > most:
                msg = (
                    f"{self.name} counts {count} records showing both {concepts}, "
                    f"more than the {most} showing one of them"
                )
                raise GapError(msg)

    @property
    def held(self) -> tuple[str, ...]:
        """The concepts at least one record shows, in sorted order."""
        return tuple(concept for concept, count in self.holders.items() if count > 0)


@dataclass(frozen=True, slots=True, eq=False)
class CellRecords:
    """One cell's records, observed as a dataset of their own.

    Attributes:
        observed: How many of the cell's records show each concept.
        label: The cell's label, or None where cells carry no label.
        assumed: The concepts the cell treats as held though no record of it shows them: those only
            another label's mapping rows name (ADR `research/bko-formal-gap-definition`).
    """

    observed: Observed
    label: int | None
    assumed: frozenset[str]


@dataclass(frozen=True, slots=True, eq=False)
class Cells:
    """A dataset observed whole and in each cell of its grid: what every gap definition reads.

    Attributes:
        whole: Every record, observed as one dataset.
        each: Each cell's records in grid order, a cell no record falls in included; a read-only
            copy of the mapping given.
    """

    whole: Observed
    each: Mapping[Cell, CellRecords]

    def __post_init__(self) -> None:
        object.__setattr__(self, "each", MappingProxyType(dict(self.each)))


def cell_key(cell: Cell) -> str:
    """The cell's key as text, its parts joined by `/`: what its fragment and log lines name."""
    return "/".join(str(part) for part in cell)


def observe_records(
    frame: pd.DataFrame,
    rows: Iterable[FieldMapping],
    *,
    name: str,
    pairs: Sequence[tuple[str, str]] = (),
    several: Sequence[Several] = (),
) -> Observed:
    """Count the records of `frame` that show each concept `rows` map.

    A record shows a concept when any row mapping it applies, so a record two such rows map counts
    once.

    Args:
        frame: The records: the training split, never the test split (ADR
            `research/uci-evaluation-frame`).
        rows: The field mappings.
        name: The dataset's source name.
        pairs: The `(narrow, broad)` pairs whose records showing both are counted in
            `Observed.both`, such as `bko.gaps.contradictions.is_a_pairs` lists.
        several: Each broad concept, after the sorted tuple of its narrow ones, whose records
            showing any of them are counted in `Observed.several`.

    Raises:
        GapError: If `frame` holds no record, a row reads a field it lacks, or a pair, or an entry
            of `several`, names a concept `rows` do not map or the same concept twice.
    """
    shows = record_shows(frame, rows, name=name)
    _check_pairs(name, shows, (*pairs, *_member_pairs(several)))
    return _whole(name, shows, pairs, several)


def record_cells(
    frame: pd.DataFrame,
    rows: Iterable[FieldMapping],
    *,
    name: str,
    axes: CellAxes,
    pairs: Sequence[tuple[str, str]] = (),
    several: Sequence[Several] = (),
) -> Cells:
    """Observe the records of `frame` whole and in each cell of `axes` and the label.

    A cell assumes the concepts only another label's rows name: every row naming one reads the
    label and admits no record of the cell's label (ADR `research/bko-formal-gap-definition`).
    Records and their cells are paired by position, so any index will do.

    Args:
        frame: The records, with the axes' fields and `target` beside the fields the rows read:
            the training split, never the test split (ADR `research/uci-evaluation-frame`).
        rows: The field mappings.
        name: The dataset's source name; a cell's fragment takes it followed by the cell's key.
        axes: The cell axes.
        pairs: As `observe_records`, counted whole and in each cell.
        several: As `pairs`.

    Raises:
        GapError: As `observe_records`, or if `frame` lacks a cell column.
        ContractError: As `bko.datasets.cells.cell_keys`, for a value outside its codes.
    """
    missing = sorted({*axes.fields, LABEL} - {str(column) for column in frame.columns})
    if missing:
        msg = f"the cells read fields {name} lacks: {', '.join(missing)}"
        raise GapError(msg)
    mappings = tuple(rows)
    shows = record_shows(frame, mappings, name=name)
    _check_pairs(name, shows, (*pairs, *_member_pairs(several)))
    whole = _whole(name, shows, pairs, several)
    keys = cell_keys(frame, axes=axes)
    assumed = {label: _only_other_labels(mappings, label) for label in sorted(LABEL_CODES)}
    each: dict[Cell, CellRecords] = {
        cell: CellRecords(
            _member(name, shows, keys, cell, pairs, several), cell[2], assumed[cell[2]]
        )
        for cell in cell_grid(frame, axes)
    }
    return Cells(whole=whole, each=each)


def observe_population(
    population: Population, rows: Iterable[CodeMapping], *, name: str
) -> Observed:
    """Count the patients of `population` who show each concept `rows` map.

    A patient shows a concept when they had one of its codes by the snapshot date: the case rule of
    `bko.datasets.synthea.subjects`, so every detector reads the same cases.

    Raises:
        GapError: If `population` holds no patient.
    """
    return _whole(name, _population_shows(population, rows))


def population_cells(
    population: Population,
    rows: Iterable[CodeMapping],
    *,
    name: str,
    edges: Sequence[int] = SYNTHEA_AGE_BAND_EDGES,
) -> Cells:
    """Observe the patients of `population` whole and in each age-sex cell.

    Synthea's cells carry no label, since E2's label is the ablated condition (ADR
    `research/bko-formal-gap-definition`), so no cell assumes a concept.

    Args:
        population: The population.
        rows: The code mappings.
        name: The dataset's source name; a cell's fragment takes it followed by the cell's key.
        edges: Age band starts; E2 passes its ablation's, so every detector reads one grid.

    Raises:
        GapError: If `population` holds no patient.
    """
    shows = _population_shows(population, rows)
    whole = _whole(name, shows)
    people = subjects(population, codes=frozenset())
    axes = person_axes(edges)
    keys = cell_keys(people, axes=axes)[list(axes.columns[:2])]
    grid = dict.fromkeys((band, sex) for band, sex, _ in cell_grid(people, axes))
    each: dict[Cell, CellRecords] = {
        cell: CellRecords(_member(name, shows, keys, cell), None, frozenset()) for cell in grid
    }
    return Cells(whole=whole, each=each)


def dataset_fragment(observed: Observed, *, held: Collection[str] | None = None) -> BKB:
    """The fragment of `observed`: P(concept) = its share of the records, per held concept.

    Args:
        observed: The records' holders.
        held: The concepts given a prior, of those a record shows; every one when omitted. A
            concept a record shows that `held` leaves out gets no S-node, since a prior grounds its
            concept whatever the anchor.

    Returns:
        One I-node and one prior S-node per concept given a prior, in sorted order, named
        `observed.name`.
    """
    fragment = BKB(observed.name)
    for concept in observed.held:
        if held is None or concept in held:
            fragment.add_inode(concept, INDIVIDUAL)
            fragment.add_snode(concept, INDIVIDUAL, observed.holders[concept] / observed.records)
    return fragment


def conditional_fragment(observed: Observed) -> BKB:
    """`dataset_fragment` of `observed` plus one conditional S-node per pair `observed.both` holds.

    A pair `(narrow, broad)` whose narrow concept some record shows gets the S-node
    P(broad | narrow) = the share of the records showing `narrow` that also show `broad`, its head
    the broad concept, its tail the narrow one; the broad concept's I-node is added if no record
    shows it. A pair whose narrow concept no record shows gets none, since its share is 0/0. A
    conditional of 0 is kept: it states that no record showing the narrow concept shows the broad
    one, which the data says.

    The fragment is a table of per-pair shares, not a BKB to reason over: the broad concept's prior
    and its conditionals share one source and overlap, so a broad concept with several narrow ones,
    or an indirect `is_a` ancestor, gets one overlapping S-node per narrow one, and no reasoning
    over the joint (`bko.bkb.reason`) reads it. It never feeds grounding or gap detection either:
    instantiation ignores probabilities, so a conditional would ground its broad concept. No gap
    definition, share or prompt reads this fragment (ADR `research/dataset-fragment-encoding`).

    Returns:
        The priors in sorted order, then the conditionals in sorted pair order, named
        `observed.name`.
    """
    fragment = dataset_fragment(observed)
    for (narrow, broad), both in sorted(observed.both.items()):
        holders = observed.holders[narrow]
        if holders > 0:
            fragment.add_inode(broad, INDIVIDUAL)
            fragment.add_snode(broad, INDIVIDUAL, both / holders, [(narrow, INDIVIDUAL)])
    return fragment


def _observed(
    name: str,
    records: int,
    holders: dict[str, int],
    both: dict[tuple[str, str], int],
    several: dict[Several, AnyNarrow],
) -> Observed:
    if records == 0:
        msg = f"{name} holds no record, so no concept has a share"
        raise GapError(msg)
    return Observed(
        name=name, records=records, holders=MappingProxyType(holders), both=both, several=several
    )


def record_shows(frame: pd.DataFrame, rows: Iterable[FieldMapping], *, name: str) -> pd.DataFrame:
    """Whether each record of `frame`, by position, shows each concept `rows` map, in sorted order.

    A record shows a concept when any row mapping it applies (`bko.ontology.schema.shown`).

    Raises:
        GapError: If a row reads a field `frame` lacks.
    """
    mappings = tuple(rows)
    fields = [str(column) for column in frame.columns]
    missing = sorted({clause.field for row in mappings for clause in row.when} - set(fields))
    if missing:
        msg = f"the rows read fields {name} lacks: {', '.join(missing)}"
        raise GapError(msg)
    records = [
        dict(zip(fields, values, strict=True))
        for values in frame.itertuples(index=False, name=None)
    ]
    shows = [shown(record, mappings) for record in records]
    columns = {
        concept: [concept in one for one in shows] for concept in sorted(by_concept(mappings))
    }
    return pd.DataFrame(columns, index=pd.RangeIndex(len(records)), dtype=bool)


def _population_shows(population: Population, rows: Iterable[CodeMapping]) -> pd.DataFrame:
    """Whether each patient, by position, shows each concept `rows` map, by `subjects`' rule."""
    by_concept: dict[str, set[str]] = {}
    for row in rows:
        by_concept.setdefault(row.concept, set()).add(row.snomed)
    columns = {
        concept: subjects(population, codes=frozenset(codes))[LABEL].to_numpy(dtype=bool)
        for concept, codes in sorted(by_concept.items())
    }
    return pd.DataFrame(columns, index=pd.RangeIndex(len(population.patients)), dtype=bool)


def _whole(
    name: str,
    shows: pd.DataFrame,
    pairs: Sequence[tuple[str, str]] = (),
    several: Sequence[Several] = (),
) -> Observed:
    holders = {str(concept): int(shows[concept].sum()) for concept in shows.columns}
    return _observed(name, len(shows), holders, _both(shows, pairs), _several(shows, several))


def _check_pairs(name: str, shows: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> None:
    """Refuse a pair `_both` cannot count over `shows`.

    Raises:
        GapError: If a pair names a concept `shows` has no column for, or the same concept twice.
    """
    unmapped = sorted({concept for pair in pairs for concept in pair} - set(shows.columns))
    if unmapped:
        msg = f"the pairs name concepts {name}'s rows do not map: {', '.join(unmapped)}"
        raise GapError(msg)
    same = sorted({narrow for narrow, broad in pairs if narrow == broad})
    if same:
        msg = f"the pairs join concepts to themselves: {', '.join(same)}"
        raise GapError(msg)


def _both(shows: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """How many records `shows` marks with both concepts of each pair `_check_pairs` passed."""
    return {(narrow, broad): int((shows[narrow] & shows[broad]).sum()) for narrow, broad in pairs}


def _member_pairs(several: Iterable[Several]) -> list[tuple[str, str]]:
    """Each narrow concept of each entry of `several` with the entry's broad one."""
    return [(narrow, broad) for given, broad in several for narrow in given]


def _several(shows: pd.DataFrame, several: Sequence[Several]) -> dict[Several, AnyNarrow]:
    """The `AnyNarrow` of each entry of `several` over the records of `shows`."""
    found = {}
    for given, broad in several:
        held = shows[list(given)].any(axis=1)
        found[given, broad] = AnyNarrow(int((held & shows[broad]).sum()), int(held.sum()))
    return found


def in_cell(keys: pd.DataFrame, cell: Cell) -> np.ndarray:
    """Whether each record `keys` names, by position, falls in `cell`."""
    inside = np.ones(len(keys), dtype=bool)
    for column, value in zip(keys.columns, cell, strict=True):
        inside &= keys[column].eq(value).to_numpy(dtype=bool)
    return inside


def _member(
    name: str,
    shows: pd.DataFrame,
    keys: pd.DataFrame,
    cell: Cell,
    pairs: Sequence[tuple[str, str]] = (),
    several: Sequence[Several] = (),
) -> Observed:
    """The records `keys` puts in `cell`, observed; `keys` and `shows` align by position."""
    inside = in_cell(keys, cell)
    members = shows.loc[inside]
    holders = {str(concept): int(members[concept].sum()) for concept in shows.columns}
    return Observed(
        name=f"{name}/{cell_key(cell)}",
        records=int(inside.sum()),
        holders=holders,
        both=_both(members, pairs),
        several=_several(members, several),
    )


def cell_grid(people: pd.DataFrame, axes: CellAxes) -> tuple[tuple[str, str, int], ...]:
    """Every cell of `axes` and the label, in `cell_counts`' grid order."""
    counts = cell_counts(people, axes=axes)[list(axes.columns)]
    return tuple(
        (str(first), str(second), int(label))
        for first, second, label in counts.itertuples(index=False, name=None)
    )


def by_concept(rows: Iterable[FieldMapping]) -> dict[str, list[FieldMapping]]:
    """`rows` grouped by concept, in first-seen order."""
    by_concept: dict[str, list[FieldMapping]] = {}
    for row in rows:
        by_concept.setdefault(row.concept, []).append(row)
    return by_concept


def _only_other_labels(rows: Sequence[FieldMapping], label: int) -> frozenset[str]:
    """The concepts every row naming which reads the label and admits no record of `label`."""
    return frozenset(
        concept
        for concept, mapped in by_concept(rows).items()
        if all(
            any(clause.field == LABEL and not clause.holds(label) for clause in row.when)
            for row in mapped
        )
    )
