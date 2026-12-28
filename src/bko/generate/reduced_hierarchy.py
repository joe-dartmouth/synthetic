"""A broad concept drawn given whether any of its narrow ones is present: `bko-draw`'s draw.

`selected_pairs` chooses the `is_a` pairs a draw reads: a pair no record can show both concepts of
is dropped (`one_field_disjoint`), then the rest are reduced to their transitive reduction.
`ReducedHierarchy` holds them with `bko.generate.hierarchy.Hierarchy`'s surface. Its `at` reads
each broad concept `B`'s part at a cell: `pair_weights`' two counts with "any narrow concept
present" in place of the narrow one, their shrunk ratio as the conditional `c`, and the complement
that follows from `c`, `B`'s share `s_B` and `P`, the chance that any narrow concept is present,
each drawn at its share, computed exactly. Where that complement would clamp, `c` is capped in its
place, so `B` keeps `s_B`: `s_B / P` with complement 0, or `1 - (1 - s_B) / P` with complement 1.
Where the union is `always_present`, `B` is drawn at `c` alone and does not keep `s_B`. `P` is the
product rule's, so a nested pair and two narrow concepts sharing a descendant are refused. A frame
left with no pair draws each concept at its share (ADR `research/bkb-direct-generation`).

`hierarchy_for` builds what a `DrawSpec` reads and `draw_present` decides presence through it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import prod
from typing import NamedTuple, cast

from bko.gaps.contradictions import is_a_pairs
from bko.gaps.observe import Cell, Observed, Several, by_concept, cell_key
from bko.gaps.shares import draw_order
from bko.generate.draw_spec import DrawSpec
from bko.generate.hierarchy import (
    Hierarchy,
    PairPart,
    always_present,
    broad_chance,
    conditional,
    fused_counts,
    pair_weights,
)
from bko.ontology.schema import Codes, FieldMapping
from bko.ontology.terms import Ontology


logger = logging.getLogger("bko.generate.hierarchy")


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
    read = [_one_field([row for row in rows if row.concept == name]) for name in (narrow, broad)]
    if read[0] is None or read[1] is None:
        return False
    return read[0].field == read[1].field and read[0].codes.isdisjoint(read[1].codes)


def _one_field(rows: Sequence[FieldMapping]) -> Codes | None:
    """The one field every row of a concept reads by codes, with all its codes; else None."""
    clauses = [row.when[0] for row in rows if len(row.when) == 1]
    codes = [clause for clause in clauses if isinstance(clause, Codes)]
    if len(codes) != len(rows) or len({clause.field for clause in codes}) != 1:
        return None
    return Codes(codes[0].field, frozenset[int]().union(*(clause.codes for clause in codes)))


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
    """What a broad concept's draw reads over several narrow concepts, or where it is capped.

    Attributes:
        given: The narrow concepts, sorted; it is drawn given whether any of them is present.
        both: The weighted records showing any narrow concept and the broad one.
        narrow: The weighted records showing any narrow concept.
        any_share: `P`, the draw's chance that any narrow concept is present.
        pseudo: The pseudo-count.
        conditional: Its chance when any narrow concept is present, after the cap.
        complement: Its chance when none is; None where the union is `always_present`.
        capped: Whether the conditional was capped, at complement 0 or 1.
    """

    given: tuple[str, ...]
    both: float
    narrow: float
    any_share: float
    pseudo: float
    conditional: float
    complement: float | None
    capped: bool


type Part = PairPart | SeveralPart
"""What a broad concept's draw reads at a cell. One unclamped narrow concept's is a `PairPart`."""


class ReducedHierarchy:
    """The pairs `selected_pairs` keeps, and the order presence is decided in.

    Attributes:
        selection: Every `is_a` pair of the drawn concepts, kept, dropped or implied.
        pairs: The kept pairs.
        several: Each broad concept over several narrow ones, after their sorted tuple, by broad
            concept: what `bko.gaps.observe.Observed.several` counts for `at`.
        order: The concepts drawn, in the order their uniforms are drawn.
        decided: `order` with each narrow concept before its broad one.
        pseudo: The pseudo-count.
        draws: Whether any pair is kept; without one each concept is drawn at its share alone.
    """

    def __init__(
        self,
        order: Sequence[str],
        inner_of: Mapping[str, str],
        ontologies: Mapping[str, Ontology],
        *,
        rows: Sequence[FieldMapping],
        pseudo: float,
    ) -> None:
        """`order` and `inner_of` are `Hierarchy`'s; `rows` are the mapping rows of the concepts.

        Raises:
            ValueError: If `inner_of` names a nested pair, if two narrow concepts of one broad
                concept share a descendant among the kept pairs, or if the pairs form a cycle.
        """
        if inner_of:
            nested = ", ".join(f"{inner} in {outer}" for outer, inner in sorted(inner_of.items()))
            msg = f"a reduced conditional draw cannot read the nested pairs {nested}"
            raise ValueError(msg)
        self.selection = selected_pairs(is_a_pairs(order, ontologies), rows)
        self.pairs = self.selection.kept
        self.order = tuple(order)
        self.decided = draw_order(order, self.pairs)
        self._given: dict[str, tuple[str, ...]] = {
            broad: tuple(narrow for narrow, above in self.pairs if above == broad)
            for broad in self.decided
            if any(above == broad for _, above in self.pairs)
        }
        if shared := _sharing(self._given):
            msg = f"the narrow concepts of {', '.join(shared)} share a descendant, so the chance"
            msg += " that any is present is not the product of their shares"
            raise ValueError(msg)
        self.several: tuple[Several, ...] = tuple(
            (given, broad) for broad, given in sorted(self._given.items()) if len(given) > 1
        )
        self.pseudo = pseudo
        self.draws = bool(self.pairs)

    def at(self, cell: Observed, group: Observed, share: Mapping[str, float]) -> dict[str, Part]:
        """Each broad concept's part at a cell, in `decided` order; empty where no pair is kept.

        `cell` and `group` must count `pairs` and `several`; `share` is each concept's.
        """
        return {
            broad: self._part(broad, given, cell, group, share)
            for broad, given in self._given.items()
        }

    def _part(
        self,
        broad: str,
        given: tuple[str, ...],
        cell: Observed,
        group: Observed,
        share: Mapping[str, float],
    ) -> Part:
        """`broad`'s part: `Hierarchy.at`'s arithmetic on the union, capped where it would clamp."""
        if len(given) == 1:
            both, held = pair_weights(cell, group, (given[0], broad))
        else:
            key = (given, broad)
            both, held = fused_counts(
                cell.several[key], group.several[key], group, shown=f"union under {broad}"
            )
        chance = conditional(both=both, narrow=held, pseudo=self.pseudo)
        any_share = 1 - prod((1 - Fraction(share[narrow]) for narrow in given), start=Fraction(1))
        complement, capped = None, False
        if not always_present(any_share):
            complement, capped = broad_chance(
                share_broad=share[broad],
                share_narrow=any_share,
                given=chance,
                narrow_present=False,
            )
        weights = float(both), float(held)
        if len(given) == 1 and not capped:
            return PairPart(given[0], *weights, self.pseudo, chance, complement, clamped=False)
        if capped:
            kept = Fraction(share[broad])
            chance = float(kept / any_share if complement == 0 else 1 - (1 - kept) / any_share)
        return SeveralPart(
            given, *weights, float(any_share), self.pseudo, chance, complement, capped
        )

    def present(
        self,
        present: set[str],
        uniforms: Sequence[float],
        share: Mapping[str, float],
        parts: Mapping[str, Part],
    ) -> set[str]:
        """`Hierarchy.present`, a `SeveralPart` read by whether any of its `given` is present."""
        drawn = dict(zip(self.order, uniforms, strict=True))
        for concept in self.decided:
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

        The line ends in the broad concepts over several narrow ones, then in the capped ones,
        each list sorted and written only when it holds one. `nested` and `shared` read 0, since
        `__init__` refuses both shapes.
        """
        several = [broad for _, broad in self.several]
        capped = sorted(b for b, p in parts.items() if isinstance(p, SeveralPart) and p.capped)
        logger.info(
            "pairs arm=%s holdout=%d fill=%s key=%s kept=%d dropped=%d implied=%d several=%d"
            " nested=0 shared=0 no_pair=%s capped=%d%s%s",
            arm,
            holdout,
            fill,
            cell_key(cell),
            *map(len, self.selection),
            len(several),
            not self.draws,
            len(capped),
            f" several_concepts={','.join(several)}" if several else "",
            f" capped_concepts={','.join(capped)}" if capped else "",
        )


def _any_given(part: Part, present: set[str]) -> bool:
    """Whether a narrow concept `part` is drawn given is among `present`."""
    given = (part.given,) if isinstance(part, PairPart) else part.given
    return any(narrow in present for narrow in given)


def _sharing(given: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The broad concepts two of whose narrow ones share a descendant, each its own, sorted.

    `given` holds each broad concept's narrow ones, a concept's own entry after its narrow ones'.
    """
    below: dict[str, frozenset[str]] = {}
    for broad, narrows in given.items():
        below[broad] = frozenset({broad}).union(*(below.get(n, {n}) for n in narrows))
    return tuple(
        sorted(
            broad
            for broad, narrows in given.items()
            if any(
                not below.get(first, frozenset({first})).isdisjoint(below.get(second, {second}))
                for first, second in combinations(narrows, 2)
            )
        )
    )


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
        return ReducedHierarchy(order, inner_of, ontologies, rows=rows, pseudo=spec.hierarchy)
    return Hierarchy(order, inner_of, ontologies, pseudo=spec.hierarchy)


def unions(hierarchy: Hierarchy | ReducedHierarchy | None) -> tuple[Several, ...]:
    """What `hierarchy` reads in `Observed.several`; empty but for a `ReducedHierarchy`."""
    return hierarchy.several if isinstance(hierarchy, ReducedHierarchy) else ()


def draw_present(
    hierarchy: Hierarchy | ReducedHierarchy,
    present: set[str],
    uniforms: Sequence[float],
    share: Mapping[str, float],
    parts: Mapping[str, Part],
) -> set[str]:
    """`hierarchy.present` over `parts`, its own `at`'s."""
    if isinstance(hierarchy, ReducedHierarchy):
        return hierarchy.present(present, uniforms, share, parts)
    return hierarchy.present(present, uniforms, share, cast("Mapping[str, PairPart]", parts))
