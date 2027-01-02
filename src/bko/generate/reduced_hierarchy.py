"""A broad concept drawn given whether any of its narrow ones is present: `bko-draw`'s draw.

`selected_pairs` chooses the `is_a` pairs a draw reads: a pair no record can show both concepts of
is dropped (`one_field_disjoint`), then the rest are reduced to their transitive reduction.
`ReducedHierarchy` holds them with `bko.generate.hierarchy.Hierarchy`'s surface. Its `at` reads
each broad concept `B`'s part at a cell: `pair_weights`' two counts with "any narrow concept
present" in place of the narrow one, their shrunk ratio as the conditional `c`, and the complement
that follows from `c`, `B`'s share `s_B` and `P`, the draw's own chance that any narrow concept is
present, computed exactly (`bko.generate.absent_sets`), whether or not two of them share a
descendant or are drawn as one category (`bko.generate.exclusive`). Where that complement would
clamp, `c` is capped in its place, so `B` keeps `s_B`:
`s_B / P` with complement 0, or `1 - (1 - s_B) / P` with complement 1. Where the union is
`always_present`, `B` is drawn at `c` alone and does not keep `s_B`. Where any narrow concept is
drawn in a category, a `P` within `ROUNDING` of 1 is read as 1, for the float shares of concepts
that fill a group can sum to just under 1.

A nested pair's outer concept is present wherever its inner one is, and the inner one is not among
its narrow ones. Where the inner one is absent, the outer one's part is read the same way, with `P`
given that absence, the `residual` chance that keeps `s_B` in place of `s_B`, and in place of `c`
the chance that makes `c` hold over every record showing a narrow concept. A frame left with no
pair and no nested pair draws each concept at its share (ADR `research/bkb-direct-generation`).

`hierarchy_for` builds what a `DrawSpec` reads and `draw_present` decides presence through it;
`share_present` decides it where a draw reads no pair.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Final, NamedTuple, cast

from bko.gaps.contradictions import is_a_pairs
from bko.gaps.observe import Cell, Observed, Several, by_concept, cell_key
from bko.gaps.shares import draw_order
from bko.generate.absent_sets import ROUNDING, Graph, absent, count_sets, graph_of, residual
from bko.generate.draw_spec import DrawSpec
from bko.generate.exclusive import (
    NO_GROUPS,
    Category,
    Exclusive,
    exclusive_groups,
    one_field,
)
from bko.generate.hierarchy import (
    Hierarchy,
    PairPart,
    always_present,
    broad_chance,
    conditional,
    fused_counts,
    pair_weights,
)
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology


# `bko.generate.hierarchy`'s logger, so a run log keeps the `pairs` and `hier` lines under one name.
logger = logging.getLogger("bko.generate.hierarchy")

NO_CATEGORIES: Final[Mapping[str, Category]] = MappingProxyType({})
"""The categories of a draw with no exclusive group."""


class Selection(NamedTuple):
    """A draw's `is_a` pairs, each `(narrow, broad)`, in three sorted groups.

    Attributes:
        kept: The pairs the draw reads.
        dropped: The pairs of `one_field_disjoint` concepts.
        implied: The rest: the pairs a path of kept ones implies.
    """

    kept: tuple[tuple[str, str], ...]
    dropped: tuple[tuple[str, str], ...]
    implied: tuple[tuple[str, str], ...]


def one_field_disjoint(narrow: str, broad: str, rows: Sequence[FieldMapping]) -> bool:
    """Whether both concepts hold on disjoint codes of one field alone, so no record shows both.

    Every row of either concept must hold one `Codes` clause, all on one field: a second field, a
    second clause or a threshold keeps the pair.
    """
    read = [one_field([row for row in rows if row.concept == name]) for name in (narrow, broad)]
    if read[0] is None or read[1] is None:
        return False
    return read[0].field == read[1].field and read[0].codes.isdisjoint(read[1].codes)


def transitive_reduction(pairs: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    """The pairs no path of other pairs implies, sorted.

    Raises:
        ValueError: If the pairs form a cycle, whose reduction is not unique.
    """
    every = sorted(set(pairs))
    above: dict[str, set[str]] = {}
    for narrow, broad in every:
        above.setdefault(narrow, set()).add(broad)
    order = draw_order({concept for pair in every for concept in pair}, every)
    reached: dict[str, frozenset[str]] = {}
    for concept in reversed(order):
        up = above.get(concept, set())
        reached[concept] = frozenset(up).union(*(reached[broad] for broad in up))
    return tuple(
        (narrow, broad)
        for narrow, broad in every
        if not any(broad in reached[other] for other in above[narrow])
    )


def selected_pairs(pairs: Iterable[tuple[str, str]], rows: Sequence[FieldMapping]) -> Selection:
    """`pairs` less the `one_field_disjoint` ones, then their transitive reduction.

    The drop comes first, so a pair implied only through a dropped one is kept.

    Raises:
        ValueError: As `transitive_reduction`.
    """
    mapped: Mapping[str, Sequence[FieldMapping]] = by_concept(rows)
    every = sorted(set(pairs))
    dropped = tuple(
        (narrow, broad)
        for narrow, broad in every
        if one_field_disjoint(narrow, broad, (*mapped[narrow], *mapped[broad]))
    )
    left = sorted(set(every).difference(dropped))
    kept = transitive_reduction(left)
    return Selection(kept, dropped, tuple(sorted(set(left).difference(kept))))


@dataclass(frozen=True, slots=True)
class SeveralPart:
    """What a broad concept's draw reads over several narrow concepts, capped, or nested.

    With an `inner`, it is present wherever that is, and the chances are those where that is
    absent: `any_share` is 0 where no narrow concept can then be present, and both chances are the
    `residual`; it is 0 too, with a conditional of 1 and no complement, where `inner` is
    `always_present`.

    Attributes:
        given: The narrow concepts, sorted, but `inner`; it is drawn given whether any of them is
            present. Empty only for an outer concept with no other narrow one.
        both: The weighted records showing any narrow concept and the broad one.
        narrow: The weighted records showing any narrow concept.
        any_share: `P`, the draw's chance that any narrow concept is present.
        pseudo: The pseudo-count.
        conditional: Its chance when any narrow concept is present, after the cap.
        complement: Its chance when none is; None where the union or `inner` is `always_present`.
        capped: Whether the conditional was capped, at complement 0 or 1.
        inner: The nested inner concept of an outer one.
        inner_share: `inner`'s share.
        shared: Whether two of `given` share a descendant, so `P` is not the product rule's.
    """

    given: tuple[str, ...]
    both: float
    narrow: float
    any_share: float
    pseudo: float
    conditional: float
    complement: float | None
    capped: bool
    inner: str | None = None
    inner_share: float | None = None
    shared: bool = False


type Part = PairPart | SeveralPart
"""What a broad concept's draw reads at a cell. One unclamped narrow concept's is a `PairPart`,
unless the broad one is a nested outer concept."""


class ReducedHierarchy:
    """The pairs `selected_pairs` keeps, the nested ones, and the order presence is decided in.

    Attributes:
        selection: Every `is_a` pair of the drawn concepts, kept, dropped or implied.
        pairs: The kept pairs.
        graph: What presence is decided through: `pairs` and the nested pairs of drawn concepts.
        several: Each broad concept over several narrow ones, after their sorted tuple, by broad
            concept: what `bko.gaps.observe.Observed.several` counts for `at`.
        order: The concepts drawn, in the order their uniforms are drawn.
        decided: `order` with each narrow or inner concept before its broad or outer one.
        shared: The broad concepts two of whose narrow ones share a descendant, sorted.
        pseudo: The pseudo-count.
        exclusive: The groups of concepts drawn as one category, and those left to a draw of each
            concept: a group with a kept pair's broad concept. A nested pair's two share a code, so
            their field holds no group.
        draws: Whether any pair is kept or nested; else each concept is drawn at its share alone.
    """

    def __init__(
        self,
        order: Sequence[str],
        inner_of: Mapping[str, str],
        ontologies: Mapping[str, Ontology],
        *,
        rows: Sequence[FieldMapping],
        pseudo: float,
        exclusive: bool = False,
    ) -> None:
        """`order` and `inner_of` are `Hierarchy`'s; `rows` are the mapping rows of the concepts.

        `exclusive` draws the concepts of each of `exclusive_groups` as one category.

        Raises:
            ValueError: If the kept and nested pairs form a cycle, as where an outer concept is
                its inner one's descendant, or as `bko.generate.absent_sets.count_sets`.
        """
        self.selection = selected_pairs(is_a_pairs(order, ontologies), rows)
        self.pairs = self.selection.kept
        self.order = tuple(order)
        drawn = frozenset(order)
        inner = {outer: one for outer, one in inner_of.items() if {outer, one} <= drawn}
        edges = {*self.pairs, *((one, outer) for outer, one in inner.items())}
        self.decided = draw_order(order, edges)
        barred = {broad for _, broad in self.pairs}
        self.exclusive: Exclusive = (
            exclusive_groups(order, rows, barred=barred) if exclusive else NO_GROUPS
        )
        categories = (group.concepts for group in self.exclusive.drawn)
        self.graph: Graph = graph_of(self.decided, self.pairs, inner, categories)
        count_sets(self.graph)
        given = self.graph.narrow
        self.several: tuple[Several, ...] = tuple(
            (given[broad], broad) for broad in sorted(given) if len(given[broad]) > 1
        )
        self.shared: tuple[str, ...] = tuple(
            broad for narrow, broad in self.several if self.graph.shares_descendant(narrow)
        )
        self.pseudo = pseudo
        self.draws = bool(edges)

    def at(self, cell: Observed, group: Observed, share: Mapping[str, float]) -> dict[str, Part]:
        """Each broad or outer concept's part at a cell, in `decided` order; empty where none is.

        `cell` and `group` must count `pairs` and `several`; `share` is each concept's.
        """
        parts: dict[str, Part] = {}
        memo: dict[frozenset[str], Fraction] = {}
        kept = self.exclusive.kept(share)

        def lacking(concepts: Iterable[str]) -> Fraction:
            return absent(frozenset(concepts), self.graph, parts, kept, memo)

        for broad in self.decided:
            if broad in self.graph.narrow or broad in self.graph.inner:
                weights = self._weights(broad, cell, group)
                parts[broad] = self._part(broad, weights, share, lacking)
        return parts

    def _weights(self, broad: str, cell: Observed, group: Observed) -> tuple[Fraction, Fraction]:
        """The weighted records showing any of `broad`'s narrow concepts, with it and in all."""
        given = self.graph.narrow.get(broad, ())
        if not given:
            return Fraction(0), Fraction(0)
        if len(given) == 1:
            return pair_weights(cell, group, (given[0], broad))
        key = (given, broad)
        return fused_counts(
            cell.several[key], group.several[key], group, shown=f"union under {broad}"
        )

    def _part(
        self,
        broad: str,
        weights: tuple[Fraction, Fraction],
        share: Mapping[str, float],
        lacking: Callable[[Iterable[str]], Fraction],
    ) -> Part:
        """`broad`'s part: `Hierarchy.at`'s arithmetic on the union, capped where it would clamp.

        `lacking` is the chance that every concept it is given is absent. For an outer concept the
        arithmetic is read where its inner one is absent, and a chance within `ROUNDING` of 0 that a
        narrow one is present there, or that none is, is 0. Elsewhere a chance within `ROUNDING` of
        0 that no narrow one is present is 0 only where one of them is drawn in a category.
        """
        given, inner = self.graph.narrow.get(broad, ()), self.graph.inner.get(broad)
        both, held = weights
        chance = conditional(both=both, narrow=held, pseudo=self.pseudo)
        kept, any_share = Fraction(share[broad]), 1 - lacking(given)

        def stored(
            union: Fraction, shown: float, lacked: float | None, *, capped: bool = False
        ) -> SeveralPart:
            return SeveralPart(
                given=given,
                both=float(both),
                narrow=float(held),
                any_share=float(union),
                pseudo=self.pseudo,
                conditional=shown,
                complement=lacked,
                capped=capped,
                inner=inner,
                inner_share=None if inner is None else float(share[inner]),
                shared=broad in self.shared,
            )

        if inner is not None:
            without = lacking((inner,))
            if always_present(1 - without):
                return stored(Fraction(0), 1.0, None)
            neither = lacking((inner, *given))
            alone = without - neither
            kept = residual(share[broad], without)
            if alone <= ROUNDING:
                return stored(Fraction(0), float(kept), float(kept))
            missed = (1 - Fraction(chance)) * any_share / alone
            chance = float(max(Fraction(0), 1 - missed))
            any_share = Fraction(1) if neither <= ROUNDING else alone / without
        elif 1 - any_share <= ROUNDING and not self.graph.category.keys().isdisjoint(given):
            any_share = Fraction(1)
        if always_present(any_share):
            complement, capped = None, False
        else:
            complement, capped = broad_chance(
                share_broad=kept, share_narrow=any_share, given=chance, narrow_present=False
            )
        if capped:
            chance = float(kept / any_share if complement == 0 else 1 - (1 - kept) / any_share)
        elif inner is None and len(given) == 1:
            weighed = float(both), float(held)
            return PairPart(given[0], *weighed, self.pseudo, chance, complement, clamped=False)
        return stored(any_share, chance, complement, capped=capped)

    def present(
        self,
        present: set[str],
        uniforms: Sequence[float],
        share: Mapping[str, float],
        parts: Mapping[str, Part],
        categories: Mapping[str, Category] = NO_CATEGORIES,
    ) -> set[str]:
        """`Hierarchy.present`, a `SeveralPart` read by whether any of its `given` is present.

        An outer concept is present wherever its `inner` is, whatever its own uniform. `categories`
        are `exclusive`'s at `share`: each of their concepts is drawn through its `Category`.
        """
        drawn = dict(zip(self.order, uniforms, strict=True))
        for concept in self.decided:
            if concept in categories:
                present |= categories[concept].drawn(concept, drawn[concept])
                continue
            if self.graph.inner.get(concept) in present:
                present.add(concept)
                continue
            part = parts.get(concept)
            if part is None:
                chance = share[concept]
            elif part.complement is None or _any_given(part, present):
                chance = part.conditional
            else:
                chance = part.complement
            if drawn[concept] < chance:
                present.add(concept)
        return present

    def log(self, arm: str, holdout: int, fill: str, cell: Cell, parts: Mapping[str, Part]) -> None:
        """Log the pairs `arm` draws `cell` through and how many of their parts were capped.

        The line ends in the broad concepts over several narrow ones, then in the capped ones, each
        list sorted and written only when it holds one. `nested` counts the nested pairs, `shared`
        the broad concepts two of whose narrow ones share a descendant and `exclusive` the groups
        drawn as one category, whose fields `Exclusive.log` names.
        """
        several = [broad for _, broad in self.several]
        capped = sorted(b for b, p in parts.items() if isinstance(p, SeveralPart) and p.capped)
        logger.info(
            "pairs arm=%s holdout=%d fill=%s key=%s kept=%d dropped=%d implied=%d several=%d"
            " nested=%d shared=%d no_pair=%s capped=%d exclusive=%d%s%s",
            arm,
            holdout,
            fill,
            cell_key(cell),
            *map(len, self.selection),
            len(several),
            len(self.graph.inner),
            len(self.shared),
            str(not self.draws).lower(),
            len(capped),
            len(self.exclusive.drawn),
            f" several_concepts={','.join(several)}" if several else "",
            f" capped_concepts={','.join(capped)}" if capped else "",
        )


def _any_given(part: Part, present: set[str]) -> bool:
    """Whether a narrow concept `part` is drawn given is among `present`."""
    given = (part.given,) if isinstance(part, PairPart) else part.given
    return any(narrow in present for narrow in given)


def hierarchy_for(
    order: Sequence[str],
    inner_of: Mapping[str, str],
    ontologies: Mapping[str, Ontology],
    *,
    rows: Sequence[FieldMapping],
    spec: DrawSpec,
) -> Hierarchy | ReducedHierarchy | None:
    """What a draw at `spec` decides presence through; None unless `spec.conditional`.

    Raises:
        ValueError: As `Hierarchy`, or at `spec.reduced` as `ReducedHierarchy`.
    """
    if not spec.conditional:
        return None
    if spec.reduced and spec.hierarchy is not None:
        return ReducedHierarchy(
            order,
            inner_of,
            ontologies,
            rows=rows,
            pseudo=spec.hierarchy,
            exclusive=spec.exclusive,
        )
    return Hierarchy(order, inner_of, ontologies, pseudo=spec.hierarchy)


def unions(hierarchy: Hierarchy | ReducedHierarchy | None) -> tuple[Several, ...]:
    """What `hierarchy` reads in `Observed.several`; empty but for a `ReducedHierarchy`."""
    return hierarchy.several if isinstance(hierarchy, ReducedHierarchy) else ()


def groups_for(
    hierarchy: Hierarchy | ReducedHierarchy | None,
    order: Sequence[str],
    *,
    rows: Sequence[FieldMapping],
    spec: DrawSpec,
) -> Exclusive:
    """The groups a draw at `spec` draws as one category, `hierarchy` being its `hierarchy_for`.

    Without a hierarchy no `is_a` pair is read, so no group is left to a draw of each concept.
    """
    if isinstance(hierarchy, ReducedHierarchy):
        return hierarchy.exclusive
    if not spec.exclusive:
        return NO_GROUPS
    return exclusive_groups(order, rows)


def share_present(
    order: Sequence[str],
    inner_of: Mapping[str, str],
    present: set[str],
    share: Mapping[str, float],
    categories: Mapping[str, Category],
    uniform: Callable[[], float],
) -> set[str]:
    """`present` with the concepts of `order` a draw that reads no `is_a` pair draws.

    Each concept is present where `uniform`'s next falls below its share, and a concept of
    `categories` where its `Category` says. An outer concept is present, and takes no uniform,
    wherever its inner one is present or has share 1, and elsewhere keeps its share.
    """
    for concept in order:
        if concept in categories:
            present |= categories[concept].drawn(concept, uniform())
            continue
        inner = inner_of.get(concept)
        if inner is None:
            chance = share[concept]
        elif inner in present or share[inner] == 1:
            present.add(concept)
            continue
        else:
            chance = (share[concept] - share[inner]) / (1 - share[inner])
        if uniform() < chance:
            present.add(concept)
    return present


def draw_present(
    hierarchy: Hierarchy | ReducedHierarchy,
    present: set[str],
    uniforms: Sequence[float],
    share: Mapping[str, float],
    parts: Mapping[str, Part],
    categories: Mapping[str, Category] = NO_CATEGORIES,
) -> set[str]:
    """`hierarchy.present` over `parts`, its own `at`'s, and its groups' `categories`."""
    if isinstance(hierarchy, ReducedHierarchy):
        return hierarchy.present(present, uniforms, share, parts, categories)
    # A plain `Hierarchy`'s `at` yields `PairPart`s alone.
    return hierarchy.present(present, uniforms, share, cast("Mapping[str, PairPart]", parts))
