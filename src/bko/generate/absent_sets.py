"""The exact chance that every concept of a set is absent, under `bko-draw`'s own draw.

A `Graph` holds what presence is decided through: each broad concept's narrow ones, each nested
outer concept's inner one, and the order they are decided in. Two concepts whose descendant sets,
each holding the concept itself, are disjoint read disjoint uniforms, so they are independent;
`Graph.groups` splits a set where that holds. `absent` multiplies the groups' chances. A
one-concept group's is 1 less the concept's `marginal`. Concepts drawn as one category
(`bko.generate.exclusive`) read one uniform and no two are present together, so they, and the
concepts over them, stay in one group, and where all of a group are of one category it is absent
at 1 less the sum of their shares. Any other larger group is opened at `X`, its last
concept decided: with `R` the rest and `X`'s inner concept, `X` is absent at 1 less its complement
where its narrow concepts are absent with `R`, and at 1 less its conditional where `R` is absent
and one of them is not.

The stored chances are floats, read exactly, so a chance can round a few ulps past the one it is
subtracted from; each difference is held at 0 (ADR `research/bkb-direct-generation`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import prod
from types import MappingProxyType
from typing import Final, NamedTuple, Protocol


MAX_SETS: Final = 2**14
"""The most sets a graph's chances may be read over (`count_sets`)."""

ROUNDING: Final = Fraction(1, 2**50)
"""The difference at or below which two chances count as equal: 16 roundings of a stored chance.

A stored chance is a float in [0, 1], so it lies within `2**-54` of the value it rounds. The bound
is on the difference itself, not relative to either chance, for the error does not shrink with them.
"""


class Chances(Protocol):
    """A broad concept's two chances at a cell, as its draw stores them."""

    @property
    def conditional(self) -> float:
        """Its chance when any narrow concept is present."""
        ...

    @property
    def complement(self) -> float | None:
        """Its chance when none is; None where it is drawn at `conditional` either way."""
        ...


class Opened(NamedTuple):
    """A group split at its last concept decided.

    Attributes:
        concept: That concept.
        rest: The others, with its inner concept: all absent wherever the group is.
        below: `rest` with its narrow concepts.
    """

    concept: str
    rest: frozenset[str]
    below: frozenset[str]


@dataclass(frozen=True, slots=True, eq=False)
class Graph:
    """What a draw decides presence through; each mapping is a read-only copy of the one given.

    Attributes:
        narrow: Each broad concept's narrow ones, sorted, its nested inner one left out.
        inner: Each nested outer concept's inner one.
        place: Each concept's position in the order decided, after every one it is drawn given.
        reach: Each concept's descendants through `narrow` and `inner`, itself among them.
        category: Each concept drawn in a category, to that category's first concept. None of them
            is broad or nested.
        linked: `reach` with the first concept of each category it touches: two concepts read a
            uniform in common where their sets meet.
    """

    narrow: Mapping[str, tuple[str, ...]]
    inner: Mapping[str, str]
    place: Mapping[str, int]
    reach: Mapping[str, frozenset[str]]
    category: Mapping[str, str] = field(default_factory=dict)
    linked: Mapping[str, frozenset[str]] = field(init=False)

    def __post_init__(self) -> None:
        linked = {
            concept: under | {self.category[one] for one in under if one in self.category}
            for concept, under in self.reach.items()
        }
        object.__setattr__(self, "linked", linked)
        for name in ("narrow", "inner", "place", "reach", "category", "linked"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def shares_descendant(self, concepts: Collection[str]) -> bool:
        """Whether two of `concepts` share a descendant."""
        reached = [self.reach[concept] for concept in concepts]
        return sum(map(len, reached)) > len(frozenset[str]().union(*reached))

    def one_category(self, group: frozenset[str]) -> bool:
        """Whether every concept of `group`, one of `groups`', is drawn in its one category."""
        return group <= self.category.keys()

    def groups(self, concepts: Iterable[str]) -> tuple[frozenset[str], ...]:
        """`concepts` split into groups no two of which read a uniform in common (`linked`)."""
        found: list[tuple[frozenset[str], frozenset[str]]] = []
        for concept in concepts:
            group, reach = frozenset({concept}), self.linked[concept]
            apart = []
            for other, held in found:
                if held.isdisjoint(self.linked[concept]):
                    apart.append((other, held))
                else:
                    group, reach = group | other, reach | held
            found = [*apart, (group, reach)]
        return tuple(group for group, _ in found)

    def opened(self, group: frozenset[str]) -> Opened:
        """`group`, of two or more concepts, split at its last one decided."""
        last = max(group, key=self.place.__getitem__)
        inner = self.inner.get(last)
        rest = (group - {last}) | (frozenset() if inner is None else {inner})
        return Opened(last, rest, rest | frozenset(self.narrow.get(last, ())))


def graph_of(
    decided: Sequence[str],
    pairs: Iterable[tuple[str, str]],
    inner_of: Mapping[str, str],
    categories: Iterable[Sequence[str]] = (),
) -> Graph:
    """The graph over `decided` of the `(narrow, broad)` `pairs` and the nested `inner_of`.

    `inner_of` maps each outer concept to its inner one, and `decided` holds each concept after
    every one a pair or `inner_of` puts below it. Each of `categories` holds the concepts drawn as
    one, none of them broad or nested.
    """
    below: dict[str, list[str]] = {}
    for narrow, broad in sorted(pairs):
        if inner_of.get(broad) != narrow:
            below.setdefault(broad, []).append(narrow)
    reach: dict[str, frozenset[str]] = {}
    for concept in decided:
        under = [*below.get(concept, ())]
        if concept in inner_of:
            under.append(inner_of[concept])
        reach[concept] = frozenset({concept}).union(*(reach[one] for one in under))
    return Graph(
        narrow={concept: tuple(below[concept]) for concept in decided if concept in below},
        inner=inner_of,
        place={concept: position for position, concept in enumerate(decided)},
        reach=reach,
        category={one: concepts[0] for concepts in categories for one in concepts},
    )


def count_sets(graph: Graph) -> int:
    """How many distinct sets opening the graph's narrow concepts reaches.

    Each group, of one concept or more, reached from each broad concept's narrow ones and from each
    outer concept's with its inner one. A cell's memo can also hold an inner concept alone, at most
    one set per nested pair, which is not counted. It reads no share, so a draw is refused before
    any record is read.

    Raises:
        ValueError: If the count is above `MAX_SETS`, naming the broad or outer concept it passes
            the bound under.
    """
    asked = [(broad, frozenset(narrow)) for broad, narrow in graph.narrow.items()]
    asked += [
        (outer, frozenset({i, *graph.narrow.get(outer, ())})) for outer, i in graph.inner.items()
    ]
    seen: set[frozenset[str]] = set()
    for above, concepts in asked:
        waiting = list(graph.groups(concepts))
        while waiting:
            group = waiting.pop()
            if group in seen:
                continue
            seen.add(group)
            if len(seen) > MAX_SETS:
                msg = f"the chance that any concept under {above} is present reads more than"
                msg += f" {MAX_SETS} sets of concepts, for too many narrow concepts share"
                msg += " descendants"
                raise ValueError(msg)
            if len(group) > 1 and not graph.one_category(group):
                _, rest, below = graph.opened(group)
                waiting += (*graph.groups(rest), *graph.groups(below))
    return len(seen)


def absent(
    concepts: frozenset[str],
    graph: Graph,
    parts: Mapping[str, Chances],
    share: Mapping[str, float | Fraction],
    memo: dict[frozenset[str], Fraction],
) -> Fraction:
    """The chance that every one of `concepts` is absent; 1 for none.

    `parts` holds the chances of each broad or outer concept among `concepts` and their
    descendants, `share` every concept's, a category's summing to 1 at most, and `memo`, one per
    cell, each group's chance once read.
    """
    asked = graph.groups(concepts)
    # A stack and not recursion: a group opens once per concept it can reach, past Python's limit.
    waiting = list(asked)
    while waiting:
        group = waiting[-1]
        if group in memo:
            waiting.pop()
            continue
        if len(group) == 1:
            (concept,) = group
            memo[group] = 1 - marginal(concept, graph, parts, share, memo)
            continue
        if graph.one_category(group):
            memo[group] = 1 - sum((Fraction(share[one]) for one in group), Fraction(0))
            continue
        concept, rest, below = graph.opened(group)
        apart, under = graph.groups(rest), graph.groups(below)
        if needed := [one for one in (*apart, *under) if one not in memo]:
            waiting += needed
            continue
        given, other = parts[concept].conditional, parts[concept].complement
        neither = prod((memo[one] for one in under), start=Fraction(1))
        some = max(Fraction(0), prod((memo[one] for one in apart), start=Fraction(1)) - neither)
        lone = Fraction(given if other is None else other)
        memo[group] = neither * (1 - lone) + some * (1 - Fraction(given))
    return prod((memo[group] for group in asked), start=Fraction(1))


def marginal(
    concept: str,
    graph: Graph,
    parts: Mapping[str, Chances],
    share: Mapping[str, float | Fraction],
    memo: dict[frozenset[str], Fraction],
) -> Fraction:
    """The chance `concept` is drawn present, its arguments as `absent`'s.

    Its share where its part keeps it, or where it has none; its conditional where its part has no
    complement. A nested outer concept is present wherever its inner one is, and elsewhere at its
    `residual`, or at its conditional where its part has no complement.
    """
    part = parts.get(concept)
    if part is None:
        return Fraction(share[concept])
    held = None if part.complement is not None else Fraction(part.conditional)
    inner = graph.inner.get(concept)
    if inner is None:
        return Fraction(share[concept]) if held is None else held
    lacking = absent(frozenset({inner}), graph, parts, share, memo)
    alone = residual(share[concept], lacking) if held is None else held
    return 1 - lacking * (1 - alone)


def residual(share: float | Fraction, lacking: Fraction) -> Fraction:
    """An outer concept's chance where its inner one is absent, which `lacking` is the chance of.

    It keeps the outer concept at `share`, unless the inner one is present more often than that:
    then it is 0.
    """
    return max(Fraction(0), 1 - (1 - Fraction(share)) / lacking)
