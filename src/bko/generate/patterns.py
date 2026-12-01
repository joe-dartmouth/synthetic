"""What one cell's direct draws read, and the field-group patterns a draw copies records by.

`Sources` holds a cell's shares and the records each field may come from, and `showing` the
records showing a tree field's placed leaf. `pattern` says whether a record shows exactly a field
group's drawn concepts and `concepts_shown` which of them it shows; `matching` gives the cell's and
the label group's records that show a group's draw, `widen` the pool a group reads when neither
does, and `log_widened` writes its `widen` lines (ADR `research/bkb-direct-generation`, Decision
5). `matching` and `widen` filter once per field group and drawn pattern of a `Sources`, which
keeps their pools, so a cell's draws read the same pools without filtering again.
`bko.generate.direct` draws through them.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from bko.gaps.observe import Cell, cell_key
from bko.generate.donors import _Source
from bko.generate.fields import FieldGroup
from bko.generate.hierarchy import PairPart
from bko.generate.presence import Presence
from bko.generate.tree import leaf_concept
from bko.generate.tree_draw import Placed, leaf_at
from bko.ontology.schema import FieldMapping


logger = logging.getLogger("bko.generate.direct")

type ByConcept = Mapping[str, Sequence[FieldMapping]]
"""The mapping rows of each concept (`bko.gaps.observe.by_concept`)."""

type Drawn = tuple[tuple[str, ...], frozenset[str]]
"""A field group's fields and the concepts of it a draw holds: what its pools depend on."""


@dataclass(frozen=True, slots=True, eq=False)
class Sources:
    """What one cell's draws read: its shares and the records each field may come from.

    `everyone` gives every training record, read only when a field group widens (`widen`).
    `matched` and `widened` keep `matching`'s and `widen`'s pools per field group and drawn
    pattern; a `Sources` is read under one plan's mapping rows, so a kept pool never goes stale.
    """

    cell: Cell
    share: Mapping[str, float]
    pairs: Mapping[str, PairPart]
    own: list[_Source]
    group: list[_Source]
    banded: list[_Source]
    trees: Mapping[str, Placed]
    everyone: Callable[[], Sequence[_Source]] = tuple
    matched: dict[Drawn, tuple[list[_Source], list[_Source]]] = dataclasses.field(
        default_factory=dict, init=False
    )
    widened: dict[Drawn, tuple[list[_Source], str]] = dataclasses.field(
        default_factory=dict, init=False
    )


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


def pattern(
    group: FieldGroup, present: Collection[str], rows: ByConcept
) -> Callable[[Mapping[str, float]], bool]:
    """Whether a record shows exactly the group's drawn concepts: an absent one by no row."""

    def shows(record: Mapping[str, float]) -> bool:
        return all(
            any(row.applies(record) for row in rows[concept]) == (concept in present)
            for concept in group.concepts
        )

    return shows


def drawn(group: FieldGroup, present: Collection[str]) -> Drawn:
    """`group`'s fields and the concepts of it in `present`, which decide `pattern`'s answer."""
    return group.fields, frozenset(c for c in group.concepts if c in present)


def matching(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], list[_Source]]:
    """The cell's and the label group's records showing exactly the group's drawn concepts.

    Filtered once per group and drawn pattern of `sources`, then read from `sources.matched`.
    """
    key = drawn(group, present)
    found = sources.matched.get(key)
    if found is None:
        shows = pattern(group, present, rows)
        found = sources.matched[key] = (
            [r for r in sources.own if shows(r[1])],
            [r for r in sources.group if shows(r[1])],
        )
    return found


def concepts_shown(group: FieldGroup, record: Mapping[str, float], rows: ByConcept) -> set[str]:
    """The group's concepts `record` shows: each one some row of which it satisfies."""
    return {
        concept for concept in group.concepts if any(row.applies(record) for row in rows[concept])
    }


def widen(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], str]:
    """The pool a field group reads when neither the cell nor its label group shows its draw.

    First every training record, of either label, showing exactly the drawn pattern (`either`);
    else the label group's records whose pattern differs from the drawn one in the fewest of the
    group's concepts (`nearest`). Empty only when the label group is. Computed once per group and
    drawn pattern of `sources`, then read from `sources.widened`.
    """
    key = drawn(group, present)
    found = sources.widened.get(key)
    if found is None:
        found = sources.widened[key] = _widen(group, present, sources, rows)
    return found


def _widen(
    group: FieldGroup, present: Collection[str], sources: Sources, rows: ByConcept
) -> tuple[list[_Source], str]:
    shows = pattern(group, present, rows)
    either = [r for r in sources.everyone() if shows(r[1])]
    if either:
        return either, "either"
    drawn = set(present) & set(group.concepts)
    apart = [len(concepts_shown(group, r[1], rows) ^ drawn) for r in sources.group]
    nearest = min(apart, default=0)
    return [r for r, d in zip(sources.group, apart, strict=True) if d == nearest], "nearest"


def log_widened(
    widened: Counter[tuple[str, str]],
    tag: tuple[int, str],
    cell: Cell,
    tokens: str,
    presence: Presence,
) -> None:
    """Log one `widen` line per field and step of `cell`'s draws, then empty `widened`."""
    holdout, fill = tag
    for (field, step), times in sorted(widened.items()):
        logger.info(
            "widen holdout=%d fill=%s key=%s field=%s step=%s draws=%d%s presence=%s",
            holdout,
            fill,
            cell_key(cell),
            field,
            step,
            times,
            tokens,
            presence,
        )
    widened.clear()
