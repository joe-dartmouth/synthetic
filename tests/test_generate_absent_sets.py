"""The exact any-narrow chance and the nested draw, against hand values and full enumeration.

Every graph is planted: `is_a` pairs, nested pairs, one share per concept and one conditional per
broad concept, each `k` of 8 records at pseudo-count 0 and a label group that shows no concept. The
expected values are worked by hand as fractions; `_joint` enumerates a draw's whole joint
distribution from its stored parts, by the rule in ADR `research/bkb-direct-generation`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from fractions import Fraction
from itertools import pairwise
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pytest

from bko.datasets.uci import UCI_FRAME
from bko.gaps.observe import AnyNarrow, Observed
from bko.generate import absent_sets
from bko.generate.absent_sets import absent, count_sets, graph_of, marginal
from bko.generate.direct import _Plan
from bko.generate.draw_spec import DrawSpec
from bko.generate.hierarchy import PairPart, always_present
from bko.generate.reduced_hierarchy import Part, ReducedHierarchy, SeveralPart
from bko.ontology.terms import Ontology, Term
from tests._contradiction_fixtures import BASE_ROWS, OUTER, YW1, ontologies, row


B, D, INNER, N, N1, N2, N3, X = (
    f"HP:{name}" for name in ("B", "D", "I", "N", "N1", "N2", "N3", "X")
)

HALF: Final = Fraction(1, 2)
F: Final = Fraction

type Edges = Iterable[tuple[str, str]]


def _hierarchy(
    concepts: Iterable[str],
    edges: Edges = (),
    inner_of: Mapping[str, str] | None = None,
    pseudo: float = 0.0,
) -> ReducedHierarchy:
    """A hierarchy over `concepts`, uniforms in `bko.generate.direct`'s order, no pair dropped."""
    inner_of = inner_of or {}
    order = sorted(concepts, key=lambda concept: (concept in inner_of, concept))
    parents = {one: tuple(b for n, b in edges if n == one) for one in order}
    terms = {one: Term(one, one, up, (), (), False, ()) for one, up in parents.items()}
    rows = [row(one, f"field-{one}", 1) for one in order]
    releases = {"HP": Ontology("hpo", "test", terms)}
    return ReducedHierarchy(order, inner_of, releases, rows=rows, pseudo=pseudo)


def _parts(
    hierarchy: ReducedHierarchy,
    share: Mapping[str, float],
    eighths: Mapping[str, int],
    apart: Mapping[tuple[str, str], int] | None = None,
) -> dict[str, Part]:
    """The parts where `eighths` of 8 records showing a broad concept's narrow ones show it too.

    `apart` holds the pairs that count another number.
    """
    holders = dict.fromkeys(hierarchy.order, 8)
    none = dict.fromkeys(hierarchy.order, 0)
    both = {(narrow, broad): eighths.get(broad, 0) for narrow, broad in hierarchy.pairs}
    both |= apart or {}
    several = {key: AnyNarrow(eighths[key[1]], 8) for key in hierarchy.several}
    cell = Observed("cell", 8, holders, both, several)
    empty = dict.fromkeys(several, AnyNarrow(0, 0))
    group = Observed("group", 40, none, dict.fromkeys(both, 0), empty)
    return hierarchy.at(cell, group, share)


type Joint = dict[frozenset[str], Fraction]


def _joint(
    hierarchy: ReducedHierarchy, share: Mapping[str, float], parts: Mapping[str, Part]
) -> Joint:
    """Every set of concepts the draw can record, with its chance."""
    inner = hierarchy.graph.inner
    states: Joint = {frozenset(): F(1)}
    for concept in hierarchy.decided:
        narrow = {n for n, b in hierarchy.pairs if b == concept and n != inner.get(concept)}
        part = parts.get(concept)
        grown: Joint = {}
        for state, weight in states.items():
            if inner.get(concept) in state:
                chance = F(1)
            elif part is None:
                chance = F(share[concept])
            elif part.complement is None or not narrow.isdisjoint(state):
                chance = F(part.conditional)
            else:
                chance = F(part.complement)
            for after, held in ((state | {concept}, chance), (state, 1 - chance)):
                if held:
                    grown[after] = grown.get(after, F(0)) + weight * held
        states = grown
    assert sum(states.values()) == 1
    return states


def _chance(joint: Joint, *any_of: str, given: Iterable[str] = (), lacking: str = "") -> Fraction:
    """The chance any of `any_of` is present, in states showing a `given` one and no `lacking`."""
    given = set(given)
    held = {s: w for s, w in joint.items() if (not given or given & s) and lacking not in s}
    return sum((w for s, w in held.items() if s & set(any_of)), F(0)) / sum(held.values())


def _absent(
    hierarchy: ReducedHierarchy,
    parts: Mapping[str, Part],
    share: Mapping[str, float],
    *concepts: str,
) -> Fraction:
    return absent(frozenset(concepts), hierarchy.graph, parts, share, {})


def _near(expected: Fraction, *, abs_: float = 1e-15) -> Any:
    return pytest.approx(float(expected), rel=1e-12, abs=abs_)


# A nested pair, `I` in `B`, beside a narrow concept `N` of `B`.

NESTED: Final = _hierarchy((B, INNER, N), [(N, B)], {B: INNER})
NESTED_SHARE: Final = {INNER: 0.25, B: 0.5, N: 0.5}


def _nested(eighths: int, **share: float) -> tuple[SeveralPart, dict[str, float], Joint]:
    shares = {**NESTED_SHARE, **{f"HP:{name}": value for name, value in share.items()}}
    parts = _parts(NESTED, shares, {B: eighths})
    part = parts[B]
    assert isinstance(part, SeveralPart)
    return part, shares, _joint(NESTED, shares, parts)


def test_nested_open():
    part, shares, joint = _nested(5)
    parts = {B: part}
    assert marginal(INNER, NESTED.graph, parts, shares, {}) == F(1, 4)
    assert absent_sets.residual(shares[B], F(3, 4)) == F(1, 3)
    assert dataclasses.replace(part, complement=None) == SeveralPart(
        given=(N,),
        both=5.0,
        narrow=8.0,
        any_share=0.5,
        pseudo=0.0,
        conditional=0.5,
        complement=None,
        capped=False,
        inner=INNER,
        inner_share=0.25,
        shared=False,
    )
    assert part.complement == _near(F(1, 6))
    assert _chance(joint, B) == _near(HALF)
    assert _chance(joint, B, given=[N]) == _near(F(5, 8))


def test_nested_conditional_reads_the_narrow_concepts_whole_chance():
    """At `s_N` 1/4, `t = 1 - (3/8)(1/4)/(3/4 - 9/16)` is 1/2, where `k` for `1 - k` gives 0."""
    part, _, joint = _nested(5, N=0.25)
    assert (part.any_share, part.conditional) == (0.25, 0.5)
    assert _chance(joint, B, given=[N]) == _near(F(5, 8))


def test_nested_capped():
    part, _, joint = _nested(7)
    assert (part.conditional, part.complement, part.capped) == (_near(F(2, 3)), 0.0, True)
    assert _chance(joint, B) == _near(HALF)
    assert _chance(joint, B, given=[N]) == _near(F(3, 4))


def test_inner_always_present_forces_the_outer():
    """At a share one float below 1 a uniform can miss the inner concept, and the outer is present.

    The marginal the outer concept has above it is then 1.
    """
    part, shares, _ = _nested(5, I=math.nextafter(1.0, 0.0))
    assert (part.conditional, part.complement, part.capped) == (1.0, None, False)
    assert (part.any_share, part.inner_share) == (0.0, math.nextafter(1.0, 0.0))
    highest = math.nextafter(1.0, 0.0)
    assert NESTED.present(set(), (highest, highest, highest), shares, {B: part}) == {B}
    part, shares, _ = _nested(5, I=1.0)
    assert (part.conditional, part.complement) == (1.0, None)
    assert marginal(B, NESTED.graph, {B: part}, shares, {}) == 1


def test_no_narrow_left_draws_the_plain_chance():
    """The inner concept is `is_a` the outer one too, and leaves its narrow ones: none is left."""
    alone = _hierarchy((B, INNER), [(INNER, B)], {B: INNER})
    assert (alone.pairs, dict(alone.graph.narrow), alone.several) == (((INNER, B),), {}, ())
    share = {INNER: 0.25, B: 0.5}
    third = float(1 - HALF / F(3, 4))
    assert _parts(alone, share, {}) == {
        B: SeveralPart((), 0.0, 0.0, 0.0, 0.0, third, third, False, INNER, 0.25, False)
    }
    assert third == _near(F(1, 3))


def test_an_outer_rarer_than_its_inner_is_never_drawn_without_it():
    """Its residual is 0, so it appears at the inner concept's share, not its own."""
    part, shares, joint = _nested(5, B=0.125)
    assert (part.conditional, part.complement, part.capped) == (0.0, 0.0, True)
    assert _chance(joint, B) == F(1, 4) == marginal(B, NESTED.graph, {B: part}, shares, {})


def test_nested_pair_outside_every_kept_pair_keeps_the_plain_law():
    """The kept pair `N` in `X` is beside the nested one, whose outer has no narrow concept."""
    hierarchy = _hierarchy((B, INNER, N, X), [(N, X)], {B: INNER})
    share = {INNER: 0.3, B: 0.45, N: 0.2, X: 0.6}
    parts = _parts(hierarchy, share, {X: 5})
    assert isinstance(parts[X], PairPart)
    assert parts[B].complement == pytest.approx((0.45 - 0.3) / (1 - 0.3), rel=1e-12)
    joint = _joint(hierarchy, share, parts)
    assert _chance(joint, B) == _near(F(0.45))
    assert _chance(joint, B, given=[INNER]) == 1
    assert _chance(joint, X) == _near(F(0.6))


def test_outer_uniform_is_ignored_when_inner_is_present():
    """Each concept reads the uniform at its own place, whether or not an inner one is present."""
    inner_1, inner_2, outer_1, outer_2 = "HP:I1", "HP:I2", "HP:O1", "HP:O2"
    concepts = (inner_1, inner_2, outer_1, outer_2)
    hierarchy = _hierarchy(concepts, (), {outer_1: inner_1, outer_2: inner_2})
    assert hierarchy.order == concepts
    share = dict.fromkeys(concepts, 0.5) | {outer_1: 0.75, outer_2: 0.75}
    parts = _parts(hierarchy, share, {})
    assert (parts[outer_1].complement, parts[outer_2].complement) == (0.5, 0.5)

    def drawn(*uniforms: float) -> set[str]:
        return hierarchy.present(set(), uniforms, share, parts)

    assert drawn(0.1, 0.9, 0.99, 0.4) == {inner_1, outer_1, outer_2}
    assert drawn(0.1, 0.9, 0.0, 0.6) == {inner_1, outer_1}
    assert drawn(0.9, 0.9, 0.4, 0.6) == {outer_1}


@pytest.mark.parametrize("inner_share", [0.0, 1.0])
def test_a_nested_record_takes_one_uniform_per_concept(inner_share):
    """So the fields after the concepts read the same stream whatever is present."""
    plan = _Plan(BASE_ROWS, ontologies(), UCI_FRAME, DrawSpec(hierarchy=20.0, reduced=True))
    hierarchy = plan.hierarchy
    assert isinstance(hierarchy, ReducedHierarchy)
    (inner,) = hierarchy.graph.inner.values()
    share = {**dict.fromkeys(hierarchy.order, 0.5), inner: inner_share}
    sources: Any = SimpleNamespace(
        cell=YW1, share=share, pairs=_parts(hierarchy, share, {}), categories={}
    )
    taken, counted = np.random.default_rng(5), np.random.default_rng(5)
    present = plan._concepts(sources, taken)
    assert (OUTER in present) or not inner_share
    for _ in hierarchy.order:
        counted.random()
    assert taken.random() == counted.random()


@pytest.mark.parametrize("outer_share", [0.5, 0.125], ids=["residual", "no-residual"])
def test_inner_never_without_outer(outer_share):
    """2,000 seeded records: no inner concept without its outer one, whose rate is its marginal."""
    part, shares, joint = _nested(5, B=outer_share)
    rng = random.Random(7)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    drawn = [
        NESTED.present(set(), [rng.random() for _ in NESTED.order], shares, {B: part})
        for _ in range(2000)
    ]
    assert not [one for one in drawn if INNER in one and B not in one]
    counts = Counter(concept for one in drawn for concept in one)
    for concept in (B, INNER, N):
        assert counts[concept] / 2000 == pytest.approx(float(_chance(joint, concept)), abs=0.04)


def test_the_weights_read_the_narrow_pair_and_not_the_inner_ones():
    """The inner concept is `is_a` the outer one too, and its pair is the first of the outer's."""
    hierarchy = _hierarchy((B, INNER, N), [(INNER, B), (N, B)], {B: INNER})
    assert hierarchy.pairs == ((INNER, B), (N, B))
    part = _parts(hierarchy, NESTED_SHARE, {}, {(INNER, B): 8, (N, B): 5})[B]
    assert (part.given, part.both) == ((N,), 5.0)


# Narrow concepts that share a descendant.

DIAMOND: Final = _hierarchy((B, D, N1, N2), [(D, N1), (D, N2), (N1, B), (N2, B)])


def _diamond(eighths: int) -> tuple[Part, Joint]:
    share = dict.fromkeys((B, D, N1, N2), 0.5)
    parts = _parts(DIAMOND, share, {N1: 6, N2: 6, B: eighths})
    for narrow in (N1, N2):
        assert (parts[narrow].conditional, parts[narrow].complement) == (0.75, 0.25)
    return parts[B], _joint(DIAMOND, share, parts)


def test_diamond_any_narrow():
    """Each narrow concept alone keeps its share, and together they miss more than the product."""
    part, joint = _diamond(5)
    assert isinstance(part, SeveralPart)
    assert (part.any_share, part.shared) == (0.6875, True)
    assert DIAMOND.shared == (B,)
    assert _chance(joint, N1, N2) == F(11, 16) != F(3, 4)
    share = dict.fromkeys((B, D, N1, N2), 0.5)
    parts = _parts(DIAMOND, share, {N1: 6, N2: 6, B: 5})
    assert _absent(DIAMOND, parts, share, N1, N2) == F(5, 16)


def test_diamond_broad_open():
    part, joint = _diamond(5)
    assert (part.conditional, part.complement) == (0.625, _near(F(9, 40)))
    assert _chance(joint, B) == _near(HALF)


def test_diamond_broad_capped():
    part, joint = _diamond(6)
    assert isinstance(part, SeveralPart)
    assert (part.conditional, part.complement, part.capped) == (_near(F(8, 11)), 0.0, True)
    assert _chance(joint, B) == _near(HALF)


SHARING: Final = _hierarchy((B, D, INNER), [(D, B), (D, INNER)], {B: INNER})
"""`D` is narrow under the outer concept `B` and under its inner one `I`."""


def test_inner_and_narrow_share_a_descendant():
    share = {D: 0.25, INNER: 0.5, B: 0.75}
    parts = _parts(SHARING, share, {INNER: 8, B: 5})
    third = float(F(1, 3))
    assert third < F(1, 3)
    assert (parts[INNER].conditional, parts[INNER].complement) == (1.0, third)
    unclamped = _absent(SHARING, parts, share, INNER, D)
    assert unclamped > HALF == _absent(SHARING, parts, share, INNER)
    assert parts[B] == SeveralPart(
        given=(D,),
        both=5.0,
        narrow=8.0,
        any_share=0.0,
        pseudo=0.0,
        conditional=0.5,
        complement=0.5,
        capped=False,
        inner=INNER,
        inner_share=0.5,
        shared=False,
    )
    assert _chance(_joint(SHARING, share, parts), B) == _near(F(3, 4))


FORCING: Final = _hierarchy((B, INNER, N), [(N, INNER), (N, B)], {B: INNER})
"""`N` is narrow under the outer concept `B` and under its inner one `I`."""


def test_no_narrow_without_the_inner_reads_none_where_rounding_leaves_a_residue():
    """At `I`'s conditional 1, `N` without `I` is impossible, though the float chances leave 1e-17.

    `B` is then drawn at its residual, `1 - (1 - 3/4) / (1 - 3/4)`, which is 0.
    """
    share = {N: 0.2, INNER: 0.75, B: 0.75}
    parts = _parts(FORCING, share, {INNER: 8, B: 8})
    assert (parts[INNER].conditional,) == (1.0,)
    lacking = [_absent(FORCING, parts, share, *some) for some in ((INNER,), (INNER, N))]
    assert 0 < lacking[0] - lacking[1] < 1e-16
    assert parts[B] == SeveralPart(
        given=(N,),
        both=8.0,
        narrow=8.0,
        any_share=0.0,
        pseudo=0.0,
        conditional=0.0,
        complement=0.0,
        capped=False,
        inner=INNER,
        inner_share=0.75,
        shared=False,
    )


def test_a_narrow_concept_certain_without_the_inner_reads_no_complement():
    """At `s_N` `1 - 2**-52`, `ak` is `(3/4) 2**-52`, within `ROUNDING` of 0, so `P` is read as 1.

    `B` is then drawn at `t = 1 - (1 - 3/4)(1 - k) / (a - ak)`, which is 2/3, with no complement,
    where the exact `P`, `1 - 2**-52`, would cap it at its residual, `1 - (1 - 0.9) / (3/4)`.
    """
    part, shares, _ = _nested(6, N=1 - 2**-52, B=0.9)
    assert _absent(NESTED, {B: part}, shares, INNER, N) == F(3, 4) * F(1, 2**52)
    assert (part.any_share, part.complement, part.capped) == (1.0, None, False)
    assert part.conditional == _near(F(2, 3))
    assert marginal(B, NESTED.graph, {B: part}, shares, {}) == _near(1 - F(3, 4) * F(1, 3))


@pytest.mark.parametrize("least", [0.0, 0.99999], ids=["any-inner-share", "inner-nearly-always"])
def test_no_narrow_without_the_inner_reads_none_at_any_share(least):
    """Where the inner concept is nearly always present the residue is large beside its absence."""
    rng = random.Random(20261228)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    residues: Counter[str] = Counter()
    for _ in range(2000):
        inner = rng.uniform(least, 1.0)
        share = {N: rng.uniform(0.0, inner), INNER: inner, B: rng.random()}
        parts = _parts(FORCING, share, {INNER: 8, B: rng.randint(0, 8)})
        part = parts[B]
        assert isinstance(part, SeveralPart)
        without = _absent(FORCING, parts, share, INNER)
        neither = _absent(FORCING, parts, share, INNER, N)
        residues["above"] += neither > without
        residues["below"] += neither < without
        residues["many-ulps"] += without - neither > 64 * F(math.ulp(float(without)))
        residual = float(absent_sets.residual(share[B], without))
        assert (part.any_share, part.capped) == (0.0, False)
        assert (part.conditional, part.complement) == (residual, residual)
    assert min(residues["above"], residues["below"]) > 200
    assert (residues["many-ulps"] > 200) == (least > 0)


def test_shared_reads_each_broad_concepts_own_narrow_ones():
    """`B`'s `N1` and `N2` are apart, though its inner `I` is over `D` too; `X`'s share it."""
    hierarchy = _hierarchy(
        (B, D, INNER, N1, N2, N3, X),
        [(D, INNER), (D, N1), (D, N3), (N1, B), (N2, B), (N1, X), (N3, X)],
        {B: INNER},
    )
    assert hierarchy.several == (((N1, N2), B), ((N1, N3), X))
    assert hierarchy.shared == (X,)
    share = dict.fromkeys(hierarchy.order, 0.5)
    parts = _parts(hierarchy, share, dict.fromkeys(share, 6))
    shared = {broad: p.shared for broad, p in parts.items() if isinstance(p, SeveralPart)}
    assert (shared[B], shared[X]) == (False, True)


def test_the_pairs_line_lists_each_concept_sorted(caplog):
    """`Z` is narrow under `A`, so it is decided first and named second."""
    first, last = "HP:A", "HP:Z"
    hierarchy = _hierarchy(
        (first, last, D, N1, N2, N3),
        [(D, N1), (D, N2), (D, N3), (N1, last), (N2, last), (N3, first), (last, first)],
    )
    assert hierarchy.decided.index(last) < hierarchy.decided.index(first)
    share = dict.fromkeys(hierarchy.order, 0.5) | {first: 0.25, last: 0.25}
    parts = _parts(hierarchy, share, {N1: 6, N2: 6, N3: 6, first: 8, last: 8})
    caplog.set_level(logging.INFO)
    hierarchy.log("bko-draw", 0, "gap", YW1, parts)
    assert caplog.messages == [
        (
            "pairs arm=bko-draw holdout=0 fill=gap key=<55/female/1 kept=7 dropped=0 implied=4"
            " several=2 nested=0 shared=2 no_pair=false capped=2 exclusive=0"
            " several_concepts=HP:A,HP:Z capped_concepts=HP:A,HP:Z"
        )
    ]


def test_a_graph_holds_read_only_copies():
    narrow = {B: (N,)}
    graph = absent_sets.Graph(narrow, {}, {N: 0, B: 1}, {N: frozenset({N}), B: frozenset({N, B})})
    narrow.clear()
    assert graph.narrow == {B: (N,)}
    for held in (graph.narrow, graph.inner, graph.place, graph.reach):
        with pytest.raises(TypeError):
            held["x"] = held  # ty: ignore[invalid-assignment]


def test_difference_of_absent_chances_is_never_negative():
    """`{I, X}` over `D`: float chances put `{I, D}` absent more often than `I` alone."""
    hierarchy = _hierarchy((D, INNER, X), [(D, INNER), (D, X)])
    share = {D: 0.25, INNER: 0.5, X: 0.5}
    parts = _parts(hierarchy, share, {INNER: 8, X: 5})
    apart, under = (_absent(hierarchy, parts, share, *some) for some in ((INNER,), (INNER, D)))
    assert under > apart
    complement = parts[X].complement
    assert complement is not None
    assert _absent(hierarchy, parts, share, INNER, X) == under * (1 - F(complement))


def test_descendant_sets_hold_the_concept_itself():
    """A concept and its own narrow one are one group: 3/8 absent, where the product is 1/4."""
    hierarchy = _hierarchy((D, N1), [(D, N1)])
    share = {D: 0.5, N1: 0.5}
    parts = _parts(hierarchy, share, {N1: 6})
    assert hierarchy.graph.groups((D, N1)) == (frozenset({D, N1}),)
    assert _absent(hierarchy, parts, share, D, N1) == F(3, 8)


def test_independent_narrow_is_the_product():
    """`D` in `N1` in `B`, and `N2` in `B`: `N1`'s rounded chances move no bit of the product."""
    hierarchy = _hierarchy((B, D, N1, N2), [(D, N1), (N1, B), (N2, B)])
    share = {D: 0.3, N1: 0.7, N2: 0.1, B: 0.6}
    parts = _parts(hierarchy, share, {N1: 7, B: 5})
    given, other = F(parts[N1].conditional), parts[N1].complement
    assert other is not None
    assert F(0.3) * given + (1 - F(0.3)) * F(other) != F(0.7)
    product = (1 - F(0.7)) * (1 - F(0.1))
    assert _absent(hierarchy, parts, share, N1, N2) == product
    union = parts[B]
    assert isinstance(union, SeveralPart)
    assert (union.any_share, union.shared) == (float(1 - product), False)


# What a concept above another is drawn from: its marginal under the draw.


def test_marginal_above_an_always_present_part():
    """`N` is drawn at its conditional 5/8 under an always-present `D`, whatever its share is."""
    hierarchy = _hierarchy((B, D, N), [(D, N), (N, B)])
    share = {D: 1.0, N: 0.25, B: 0.5}
    parts = _parts(hierarchy, share, {N: 5, B: 4})
    assert (parts[N].conditional, parts[N].complement) == (0.625, None)
    assert marginal(N, hierarchy.graph, parts, share, {}) == F(5, 8)
    joint = _joint(hierarchy, share, parts)
    assert _chance(joint, N) == F(5, 8)
    assert (parts[B].conditional, parts[B].complement) == (0.5, 0.5)
    parts = _parts(hierarchy, share, {N: 5, B: 5})
    assert parts[B].complement == _near((HALF - F(25, 64)) / F(3, 8))
    assert _chance(_joint(hierarchy, share, parts), B) == _near(HALF)


def test_marginal_of_a_nested_outer():
    """1 above an always-present inner; else `1 - a(1 - t)` with no complement, `1 - a(1 - r)`."""
    for share, expected, complement in (
        ({"I": 1.0}, F(1), False),
        ({"N": 1.0}, F(5, 8), False),
        ({}, HALF, True),
        ({"B": 0.125}, F(1, 4), True),
    ):
        part, shares, joint = _nested(5, **share)
        assert (part.complement is not None) == complement
        assert marginal(B, NESTED.graph, {B: part}, shares, {}) == expected
        assert _chance(joint, B) == _near(expected)
    part, _, _ = _nested(5, N=1.0)
    assert (part.conditional, part.any_share) == (0.5, 1.0)


@pytest.mark.parametrize(
    "share", [{}, {"I": 1.0}, {"N": 1.0}, {"B": 0.125}], ids=["open", "inner", "union", "capped"]
)
def test_every_nested_part_is_json(share):
    """`trace` writes a part as JSON and refuses a `Fraction`."""
    part, _, _ = _nested(5, **share)
    found = json.loads(json.dumps(dataclasses.asdict(part), allow_nan=False))
    assert found == {**dataclasses.asdict(part), "given": [N]}


def _planted(rng: random.Random) -> tuple[ReducedHierarchy, dict[str, float], dict[str, int]]:
    """3 to 7 concepts, each `is_a` or nested pair from an earlier one to a later one."""
    concepts = [f"HP:{place}" for place in rng.sample(range(10, 99), rng.randint(3, 7))]
    edges = [
        (narrow, broad)
        for place, narrow in enumerate(concepts)
        for broad in concepts[place + 1 :]
        if rng.random() < 0.45
    ]
    inner_of = {}
    for places in pairwise(sorted(rng.sample(range(len(concepts) + 1), 3))):
        if rng.random() < 0.4 and places[1] < len(concepts) and not inner_of:
            inner_of[concepts[places[1]]] = concepts[places[0]]
    if len(concepts) > 5 and rng.random() < 0.3:
        inner_of = {concepts[-1]: concepts[0], concepts[-2]: concepts[1]}
    hierarchy = _hierarchy(concepts, edges, inner_of, pseudo=rng.choice((0.0, 0.7)))
    share = {
        one: rng.choice((0.0, 1.0)) if rng.random() < 0.12 else rng.uniform(0.05, 0.95)
        for one in concepts
    }
    return hierarchy, share, {one: rng.randint(0, 8) for one in concepts}


def test_recursion_matches_enumeration():
    """400 seeded graphs: each `P`, each kept marginal and random sets against the full joint."""
    rng = random.Random(20261227)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    shapes: Counter[str] = Counter()
    for _ in range(400):
        hierarchy, share, eighths = _planted(rng)
        parts = _parts(hierarchy, share, eighths)
        joint = _joint(hierarchy, share, parts)
        graph = hierarchy.graph
        for concept in hierarchy.order:
            found = marginal(concept, graph, parts, share, {})
            assert found == _near(_chance(joint, concept), abs_=1e-12)
        for _ in range(4):
            some = rng.sample(hierarchy.order, rng.randint(1, len(hierarchy.order)))
            found = _absent(hierarchy, parts, share, *some)
            assert found == _near(1 - _chance(joint, *some), abs_=1e-12)
        for broad, part in parts.items():
            inner = graph.inner.get(broad)
            shapes["always"] += part.complement is None
            if isinstance(part, PairPart):
                continue
            shapes.update(
                name
                for name, seen in (
                    ("nested", inner is not None),
                    ("nested-union", inner is not None and part.any_share > 0),
                    ("shared", part.shared),
                    ("capped", part.capped),
                )
                if seen
            )
            if inner is not None and always_present(_chance(joint, inner)):
                assert _chance(joint, broad) == 1
                continue
            missing = "" if inner is None else inner
            exact = _chance(joint, *part.given, lacking=missing)
            assert part.any_share == _near(exact, abs_=1e-12)
            least = F(0) if inner is None else _chance(joint, inner)
            if part.complement is not None:
                kept = max(F(share[broad]), least)
                assert _chance(joint, broad) == _near(kept, abs_=1e-12)
            if part.given and not part.capped and part.conditional > 0 and exact > 0:
                shapes["law"] += inner is not None
                given = hierarchy.pseudo + 8, hierarchy.pseudo + eighths[broad]
                wanted = F(float(F(given[1]) / F(given[0])))
                found = _chance(joint, broad, given=part.given)
                assert found == _near(wanted, abs_=1e-12)
    assert (
        min(shapes[one] for one in ("always", "nested", "nested-union", "shared", "capped", "law"))
        > 20
    )


# The planning step's count.


def test_set_count_rule():
    """Two overlapping groups, `{N1, N2}` and the `{N1, D}` it opens into, and `N1`, `D`, `N3`."""
    hierarchy = _hierarchy((B, D, N1, N2, N3), [(D, N1), (D, N2), (N1, B), (N2, B), (N3, B)])
    assert hierarchy.graph.groups((N1, N2, N3)) == ({N1, N2}, {N3})
    assert count_sets(hierarchy.graph) == 5
    share = dict.fromkeys(hierarchy.order, 0.5)
    memo: dict[frozenset[str], Fraction] = {}
    absent(
        frozenset({N1, N2, N3}),
        hierarchy.graph,
        _parts(hierarchy, share, dict.fromkeys(share, 6)),
        share,
        memo,
    )
    assert memo.keys() == {frozenset(one) for one in ({N1, N2}, {N1, D}, {N1}, {D}, {N3})}


def test_set_count_reads_the_inner_with_the_narrow_ones():
    """`{D}` for each broad concept's narrow ones, and `{I, D}` for `P` with `I` absent."""
    assert count_sets(SHARING.graph) == 2
    assert count_sets(NESTED.graph) == 2


def _dense(wide: int) -> tuple[list[str], list[tuple[str, str]]]:
    """`B` over `wide` concepts, the first over every leaf and each other one over its own.

    Opening them from the last leaves each subset of the opened ones' leaves tied to the first, so
    the sets are `2**wide + wide - 2`.
    """
    narrow, leaf = ([f"HP:{kind}{n:02}" for n in range(wide)] for kind in "NL")
    edges = [(one, B) for one in narrow]
    edges += [(one, narrow[0]) for one in leaf[1:]]
    edges += list(zip(leaf[1:], narrow[1:], strict=True))
    return [B, *narrow, *leaf[1:]], edges


def test_set_count_refuses_above_its_bound():
    """8,203 sets are held at 13 narrow concepts; the 16,398 of 14 are above the 16,384 allowed."""
    assert count_sets(_hierarchy(*_dense(13)).graph) == 2**13 + 11 == 8203
    with pytest.raises(ValueError, match="sets of concepts") as refused:
        _hierarchy(*_dense(14))
    assert str(refused.value) == (
        "the chance that any concept under HP:B is present reads more than 16384 sets of"
        " concepts, for too many narrow concepts share descendants"
    )


def test_the_set_count_refusal_names_the_concept_it_stops_at(monkeypatch):
    """`B` reads `{N}`, then `X`, a nested outer concept, `{I}`, the one past a bound of 1."""
    hierarchy = _hierarchy((B, D, INNER, N, X), [(N, B)], {X: INNER})
    assert count_sets(hierarchy.graph) == 2
    monkeypatch.setattr(absent_sets, "MAX_SETS", 1)
    with pytest.raises(
        ValueError, match=f"any concept under {X} is present reads more than 1 sets"
    ):
        count_sets(hierarchy.graph)


def test_a_deep_group_is_read_without_recursing():
    """400 narrow concepts over one leaf open one after another, each at 3/4 given it, else 1/4."""
    narrow = [f"HP:N{n:03}" for n in range(400)]
    edges = [(D, one) for one in narrow] + [(one, B) for one in narrow]
    decided = (D, *narrow, B)
    graph = graph_of(decided, edges, {})
    assert count_sets(graph) == 1 + 400 + 399
    share = dict.fromkeys(decided, 0.5)
    parts = {one: SimpleNamespace(conditional=0.75, complement=0.25) for one in narrow}
    found = absent(frozenset(narrow), graph, parts, share, {})
    assert found == (F(1, 4) ** 400 + F(3, 4) ** 400) / 2
