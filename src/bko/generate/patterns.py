"""What one cell's direct draws read, and the field-group patterns a draw copies records by.

`Sources` holds a cell's shares and the records each field may come from, and `showing` the
records showing a tree field's placed leaf. `pattern` says whether a record, or with `shown` a
source read through the `Sources`' cache, shows exactly a field group's drawn concepts, and
`concepts_shown` which of them a record shows; `matching` gives the cell's and
the label group's records that show a group's draw, `widen` the pool a group reads when neither
does, `swap` what a widened pick changes, and `log_fallback` writes a cell's `fallback` and
`widen` lines (ADR `research/bkb-direct-generation`, Decision 5). `matching` and `widen` filter
once per field group and drawn pattern of a `Sources`, which keeps their pools, so a cell's draws
read the same pools without filtering again. The filter reads each record's concepts from the
`Sources`' cache, keyed by the record's id, so each record is checked against the mapping rows
once per `Sources`. `bko.generate.direct` draws through them.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np

from bko.gaps.observe import Cell, cell_key
from bko.generate.donors import _Source
from bko.generate.draws import Draw
from bko.generate.errors import SamplingError
from bko.generate.exclusive import Category
from bko.generate.fields import FieldGroup
from bko.generate.presence import Presence
from bko.generate.reduced_hierarchy import Part
from bko.generate.tree import leaf_concept
from bko.generate.tree_draw import Placed, leaf_at
from bko.ontology.schema import FieldMapping
from bko.ontology.schema import shown as rows_shown


logger = logging.getLogger("bko.generate.direct")

type ByConcept = Mapping[str, Sequence[FieldMapping]]
"""The mapping rows of each concept (`bko.gaps.observe.by_concept`)."""

type Drawn = tuple[tuple[str, ...], frozenset[str]]
"""A field group's fields and the concepts of it a draw holds: what its pools depend on."""


@dataclass(frozen=True, slots=True, eq=False)
class Sources:
    """What one cell's draws read: its shares and the records each field may come from.

    `categories` holds each exclusive group's one draw under each of its concepts
    (`bko.generate.exclusive`). `everyone` gives every training record, read only when a field group
    widens (`widen`). `matched` and `widened` keep `matching`'s and `widen`'s pools per field group
    and drawn pattern, and `shown` each record's concepts by its id: every concept with a mapping
    row that applies to it. A `Sources` is read under one plan's mapping rows and built per cell per
    `sample` call, so nothing it keeps crosses cells or calls. A record's id is its training frame's
    index label, so the cache needs that index unique: the splits refuse a duplicate index
    (`bko.datasets.split`).
    """

    cell: Cell
    share: Mapping[str, float]
    pairs: Mapping[str, Part]
    own: list[_Source]
    group: list[_Source]
    banded: list[_Source]
    trees: Mapping[str, Placed]
    everyone: Callable[[], Sequence[_Source]]
    categories: Mapping[str, Category] = dataclasses.field(default_factory=dict)
    matched: dict[Drawn, tuple[list[_Source], list[_Source]]] = dataclasses.field(
        default_factory=dict, init=False
    )
    widened: dict[Drawn, tuple[list[_Source], Widening]] = dataclasses.field(
        default_factory=dict, init=False
    )
    shown: dict[int, frozenset[str]] = dataclasses.field(default_factory=dict, init=False)


@dataclass(frozen=True, slots=True)
class Widening:
    """How `widen` formed a pool: its step, `either` or `nearest`, and for `nearest` how far.

    Attributes:
        step: `either` or `nearest`.
        distance: The concepts of the group in which the pool's patterns differ from the drawn
            one; 0 at `either`.
    """

    step: str
    distance: int = 0


type Widened = Counter[tuple[str, str, int, int, int, int]]
"""A cell's widened picks by field, step, pool size, distance, and the concepts each pick added
to and removed from the drawn pattern (`log_fallback`)."""


def showing(
    tree: Placed, cell: Cell, rng: np.random.Generator, shown: set[str]
) -> tuple[list[_Source], list[_Source]]:
    """The cell's and the label group's records showing the leaf one uniform places.

    The leaf's concept, if it has one, joins `shown`, the draw's tree-field concepts.

    Raises:
        SamplingError: As `leaf_at`.
    """
    leaf = leaf_at(tree, rng.random(), cell)
    concept = leaf_concept(leaf)
    if concept is not None:
        shown.add(concept)
    return tree.own.get(leaf, []), tree.group.get(leaf, [])


@overload
def pattern(
    group: FieldGroup, present: Collection[str], rows: ByConcept, shown: None = None
) -> Callable[[Mapping[str, float]], bool]: ...


@overload
def pattern(
    group: FieldGroup, present: Collection[str], rows: ByConcept, shown: dict[int, frozenset[str]]
) -> Callable[[_Source], bool]: ...


def pattern(
    group: FieldGroup,
    present: Collection[str],
    rows: ByConcept,
    shown: dict[int, frozenset[str]] | None = None,
) -> Callable[[Mapping[str, float]], bool] | Callable[[_Source], bool]:
    """Whether a record shows exactly the group's drawn concepts: an absent one by no row.

    Without `shown`, the predicate reads a record. With it, the predicate reads a `_Source` and
    compares the group's concepts among the source's cached ones (`_shown`) with the drawn set.

    Raises:
        KeyError: With `shown`, at once, if a group concept has no entry in `rows`; without it,
            when the predicate reads a record.
    """
    if shown is None:

        def shows(record: Mapping[str, float]) -> bool:
            return all(
                any(row.applies(record) for row in rows[concept]) == (concept in present)
                for concept in group.concepts
            )

        return shows
    concepts = frozenset(group.concepts)
    missing = concepts.difference(rows)
    if missing:
        raise KeyError(min(missing))
    held = concepts.intersection(present)

    def cached(source: _Source) -> bool:
        return _shown(source, rows, shown) & concepts == held

    return cached


def _shown(source: _Source, rows: ByConcept, shown: dict[int, frozenset[str]]) -> frozenset[str]:
    """Every concept of `rows` the source's record shows, computed once per id into `shown`."""
    found = shown.get(source[0])
    if found is None:
        found = shown[source[0]] = rows_shown(
            source[1], (row for mapped in rows.values() for row in mapped)
        )
    return found


def drawn(group: FieldGroup, present: Collection[str]) -> Drawn:
    """`group`'s fields and the concepts of it in `present`, which decide `pattern`'s answer."""
    return group.fields, frozenset(c for c in group.concepts if c in present)


def matching(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], list[_Source]]:
    """The cell's and the label group's records showing exactly the group's drawn concepts.

    Filtered once per group and drawn pattern of `sources`, then read from `sources.matched`;
    the filter reads each record's concepts from `sources.shown`, computed once per record.
    """
    key = drawn(group, present)
    found = sources.matched.get(key)
    if found is None:
        shows = pattern(group, present, rows, sources.shown)
        found = sources.matched[key] = (
            [r for r in sources.own if shows(r)],
            [r for r in sources.group if shows(r)],
        )
    return found


def concepts_shown(group: FieldGroup, record: Mapping[str, float], rows: ByConcept) -> set[str]:
    """The group's concepts `record` shows: each one some row of which it satisfies."""
    return {
        concept for concept in group.concepts if any(row.applies(record) for row in rows[concept])
    }


def widen(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], Widening]:
    """The pool a field group reads when neither the cell nor its label group shows its draw.

    First every training record, of either label, showing exactly the drawn pattern (`either`);
    else the label group's records whose pattern differs from the drawn one in the fewest of the
    group's concepts (`nearest`), every record at that distance, whichever pattern it shows,
    in label-group order. Computed once per group and drawn pattern of `sources`, then read from
    `sources.widened`.

    Raises:
        SamplingError: If no record shows the drawn pattern and the label group holds no record.
    """
    key = drawn(group, present)
    found = sources.widened.get(key)
    if found is None:
        found = sources.widened[key] = _widen(group, present, sources, rows)
    return found


def _widen(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], Widening]:
    shows = pattern(group, present, rows, sources.shown)
    either = [r for r in sources.everyone() if shows(r)]
    if either:
        return either, Widening("either")
    if not sources.group:
        msg = f"{cell_key(sources.cell)} cannot draw {'+'.join(group.fields)}: label group"
        raise SamplingError(msg + f" {sources.cell[2]} holds no record")
    concepts = frozenset(group.concepts)
    held = concepts.intersection(present)
    apart = [len((_shown(r, rows, sources.shown) & concepts) ^ held) for r in sources.group]
    nearest = min(apart)
    pool = [r for r, d in zip(sources.group, apart, strict=True) if d == nearest]
    return pool, Widening("nearest", nearest)


def swap(
    widening: Widening,
    group: FieldGroup,
    present: set[str],
    record: Mapping[str, float],
    rows: ByConcept,
) -> tuple[int, int, int]:
    """A widened pick's distance and the group's concepts its record added and removed.

    At `nearest`, the group's concepts in `present` become the ones `record` shows; at `either`,
    `record` shows the drawn ones, so nothing changes and both counts are 0.
    """
    if widening.step != "nearest":
        return widening.distance, 0, 0
    held = present & set(group.concepts)
    shows = concepts_shown(group, record, rows)
    present -= held
    present |= shows
    return widening.distance, len(shows - held), len(held - shows)


def log_fallback(
    draws: Sequence[Draw],
    widened: Widened,
    tag: tuple[int, str],
    tokens: str,
    presence: Presence,
) -> None:
    """Log a cell's `fallback` lines, one per field, then its `widen` lines; empty `widened`.

    A `fallback` line counts the draws that read the field from outside the cell. A `widen` line
    is one per field, step, pool size and substitution of the cell's widened picks: it counts its
    draws and names the pool's size; a `nearest` line adds the distance and how many of the
    group's concepts the copied record added to and removed from the drawn pattern. `draws` are
    one cell's; a cell of none logs nothing, since none fell back or widened.
    """
    if not draws:
        return
    holdout, fill = tag
    cell = draws[0].cell
    for field, times in sorted(Counter(f for d in draws for f in d.fallback).items()):
        logger.info(
            "fallback holdout=%d fill=%s key=%s field=%s draws=%d%s presence=%s",
            holdout,
            fill,
            cell_key(cell),
            field,
            times,
            tokens,
            presence,
        )
    for (field, step, pool, distance, added, removed), times in sorted(widened.items()):
        apart = f" distance={distance} added={added} removed={removed}" if step == "nearest" else ""
        logger.info(
            "widen holdout=%d fill=%s key=%s field=%s step=%s draws=%d pool=%d%s%s presence=%s",
            holdout,
            fill,
            cell_key(cell),
            field,
            step,
            times,
            pool,
            apart,
            tokens,
            presence,
        )
    widened.clear()
