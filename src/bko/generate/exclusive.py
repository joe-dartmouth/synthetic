"""A field whose concepts exclude each other, drawn as one category.

Where several concepts are each read from one field alone, on codes no two of them share, no record
shows two of them. `exclusive_groups` finds those fields from the mapping rows; only `Codes` clauses
qualify, since two `AtLeast` clauses on one field both hold above the higher limit. At a spec with
`exclusive`, `bko.generate.direct.sample` draws such a `Group` at once: concept `i` at its share
`s_i` and none at what the shares leave, or each at `s_i` over their sum where that is above 1. The
draw takes one uniform per concept as it does without `exclusive`, and the group's first concept's
places the category; the others' are read by nothing, so every concept outside the group reads the
uniform it read before. `bko.generate.absent_sets` reads a group's concepts as dependent (ADR
`research/bkb-direct-generation`).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from typing import Final, NamedTuple

from bko.gaps.observe import by_concept
from bko.ontology.schema import Codes, FieldMapping


def one_field(rows: Sequence[FieldMapping]) -> Codes | None:
    """The one field every row of a concept reads by codes, with all its codes; else None."""
    clauses = [row.when[0] for row in rows if len(row.when) == 1]
    codes = [clause for clause in clauses if isinstance(clause, Codes)]
    if len(codes) != len(rows) or len({clause.field for clause in codes}) != 1:
        return None
    return Codes(codes[0].field, frozenset[int]().union(*(clause.codes for clause in codes)))


@dataclass(frozen=True, slots=True)
class Category:
    """A group's one draw at a cell.

    Attributes:
        concepts: The group's concepts, in the order uniforms are drawn.
        edges: The chances summed up to and including each concept's.
    """

    concepts: tuple[str, ...]
    edges: tuple[float, ...]

    def drawn(self, concept: str, uniform: float) -> frozenset[str]:
        """What `concept`'s `uniform` draws: the group's concept or none, empty but at the first."""
        if concept != self.concepts[0]:
            return frozenset()
        place = bisect_right(self.edges, uniform)
        return frozenset(self.concepts[place : place + 1])


class Group(NamedTuple):
    """Two or more concepts read from `field` alone, on disjoint codes, in the draw's order."""

    field: str
    concepts: tuple[str, ...]

    def chances(self, share: Mapping[str, float | Fraction]) -> tuple[Fraction, ...]:
        """Each concept's chance: its share, over the shares' sum where that is above 1."""
        held = [Fraction(share[concept]) for concept in self.concepts]
        total = max(Fraction(1), sum(held, Fraction(0)))
        return tuple(one / total for one in held)

    def category(self, share: Mapping[str, float | Fraction]) -> Category:
        """The group's draw where its concepts' shares are `share`'s."""
        edges = accumulate(self.chances(share))
        return Category(self.concepts, tuple(float(edge) for edge in edges))


class Exclusive(NamedTuple):
    """A draw's exclusive groups, each list in field order.

    Attributes:
        drawn: The groups drawn as one category.
        left: The groups left to the draw of each concept, for one of them is drawn given another
            concept or another is drawn present with it.
    """

    drawn: tuple[Group, ...] = ()
    left: tuple[Group, ...] = ()

    def kept(self, share: Mapping[str, float | Fraction]) -> Mapping[str, float | Fraction]:
        """Each concept's chance before any `is_a` pair: `share`, a drawn group's normalised.

        `share` itself where no group's shares sum above 1.
        """
        changed: dict[str, Fraction] = {}
        for group in self.drawn:
            chances = group.chances(share)
            if chances != tuple(Fraction(share[concept]) for concept in group.concepts):
                changed |= dict(zip(group.concepts, chances, strict=True))
        return {**share, **changed} if changed else share

    def categories(self, share: Mapping[str, float | Fraction]) -> dict[str, Category]:
        """Each drawn group's `Category` at `share`, under every one of its concepts."""
        return {
            concept: category
            for group in self.drawn
            for category in (group.category(share),)
            for concept in group.concepts
        }

    def facts(self, share: Mapping[str, float]) -> dict[str, dict[str, object]]:
        """What a trace says of each drawn group's concept.

        Its `field`, the concept whose uniform places the category, `placed_by`, and the `chance`
        it is drawn at.
        """
        return {
            concept: {
                "field": group.field,
                "placed_by": group.concepts[0],
                "chance": float(chance),
            }
            for group in self.drawn
            for concept, chance in zip(group.concepts, group.chances(share), strict=True)
        }


NO_GROUPS: Final = Exclusive()
"""The groups of a draw that reads none."""


def exclusive_groups(
    order: Sequence[str], rows: Sequence[FieldMapping], *, barred: Collection[str] = ()
) -> Exclusive:
    """The groups among the concepts of `order`, each holding its concepts in that order.

    A field holds a group when two or more concepts read it alone by codes and no code shows two of
    them; one shared code leaves the whole field with none. A concept that also reads another field
    is in no group. A group holding a `barred` concept is `Exclusive.left`.
    """
    mapped = by_concept(rows)
    held: dict[str, list[tuple[str, frozenset[int]]]] = {}
    for concept in order:
        if (read := one_field(mapped[concept])) is not None:
            held.setdefault(read.field, []).append((concept, read.codes))
    drawn: list[Group] = []
    left: list[Group] = []
    for field, members in sorted(held.items()):
        codes = [each for _, each in members]
        if len(members) < 2 or sum(map(len, codes)) > len(frozenset[int]().union(*codes)):
            continue
        group = Group(field, tuple(concept for concept, _ in members))
        (drawn if frozenset(barred).isdisjoint(group.concepts) else left).append(group)
    return Exclusive(tuple(drawn), tuple(left))
