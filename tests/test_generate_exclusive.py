"""Fields drawn as one category: which concepts form a group, its one draw, and `P` over it.

Every row, share and release is planted. `FRAME`'s field `d` holds six codes, each its own concept,
beside an unmapped code 0; `a` and `b` hold one concept each, and `c` is free. `_joint` enumerates
a reduced-hierarchy draw's whole distribution from its stored parts, so each exact chance is read
against a second route.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from functools import partial
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.frames import FrameSpec, RangeConstraint
from bko.evaluate.data import digest
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    DIRECT_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
)
from bko.evaluate.perturb import unmapped
from bko.gaps.observe import AnyNarrow, Cell, Observed
from bko.gaps.shares import SharePart
from bko.generate.absent_sets import ROUNDING, absent, count_sets
from bko.generate.direct import _Plan, plan_exclusive, plan_hierarchy, sample
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.draws import Draw
from bko.generate.exclusive import NO_GROUPS, Exclusive, Group, exclusive_groups
from bko.generate.patterns import Sources
from bko.generate.presence import Presence
from bko.generate.reduced_hierarchy import Part, ReducedHierarchy, SeveralPart
from bko.ontology.schema import AtLeast, Codes, FieldMapping
from bko.ontology.terms import Ontology, Term
from tests._contradiction_fixtures import row


F: Final = Fraction

E1, E2, E3, E4, E5, E6 = SIX = tuple(f"HP:930000{n}" for n in range(1, 7))
B: Final = "HP:9300010"
"""The broad concept, on field `b`."""
OTHER: Final = "HP:9300011"
"""A concept of its own field `a`, outside every group."""
TOP: Final = "HP:9300012"
SIDE: Final = "HP:9300013"

SIX_ROWS: Final = tuple(row(concept, "d", code) for code, concept in enumerate(SIX, start=1))
ROWS: Final = (*SIX_ROWS, row(OTHER, "a", 1), row(B, "b", 1))

FRAME: Final = FrameSpec(
    name="exclusive-toy",
    features=("age", "sex", "a", "b", "c", "d"),
    numeric=("age",),
    fractional=(),
    fraction_digits=0,
    categorical=("sex", "a", "b", "c", "d"),
    codebook={
        "sex": {0: "female", 1: "male"},
        "a": {0: "no", 1: "yes"},
        "b": {0: "no", 1: "yes"},
        "c": {0: "zero", 1: "one", 2: "two"},
        "d": {code: f"code {code}" for code in range(7)},
    },
    descriptions={name: name for name in ("age", "sex", "a", "b", "c", "d", "target")},
    ranges=(RangeConstraint("age", "a", 20, 90, "toy", "toy"),),
    label_codes=(0, 1),
    label_meanings={0: "absent", 1: "present"},
    edges=(50,),
    study="toy",
    cohort="toy patient",
)

WOMEN: Final[Cell] = ("<50", "female", 1)
MEN: Final[Cell] = ("<50", "male", 1)

ON: Final = DIRECT_ARMS[DRAW_ARM]
OFF: Final = DIRECT_ARMS[DRAW_NOEXCLUSIVE_ARM]


def _releases(*pairs: tuple[str, str]) -> dict[str, Ontology]:
    """One release over every planted concept, with `pairs` its `(narrow, broad)` `is_a` edges."""
    concepts = (*SIX, B, OTHER, TOP, SIDE)
    parents = {one: tuple(broad for narrow, broad in pairs if narrow == one) for one in concepts}
    terms = {one: Term(one, one, up, (), (), False, ()) for one, up in parents.items()}
    return {"HP": Ontology("hpo", "test", terms)}


def _train() -> pd.DataFrame:
    """Two cells of 70 records: `d` cycles its seven codes, and `a`, `b` and `c` vary beside it."""
    records = [
        {"age": 25 + k % 20, "sex": sex, "a": k % 2, "b": int(k % 7 in {1, 2}), "c": k % 3}
        | {"d": k % 7, "target": label}
        for sex, label in ((0, 1), (1, 1), (0, 0))
        for k in range(70)
    ]
    data = pd.DataFrame(records).astype(dict(FRAME.dtypes))
    data.index = pd.RangeIndex(1, len(data) + 1, name="record_id")
    return data


TRAIN: Final = _train()

FLAT: Final = _releases()
"""No `is_a` pair, so a draw reads the plain loop."""

PAIRED: Final = _releases((E1, B), (E2, B))
"""`B` over two concepts of `d`, so a draw reads the reduced hierarchy."""


def _draws(
    spec: DrawSpec,
    releases: Mapping[str, Ontology] = FLAT,
    rows: Sequence[FieldMapping] = ROWS,
    count: int = 1400,
    steps: Counter[str] | None = None,
) -> tuple[Draw, ...]:
    return sample(
        TRAIN,
        {WOMEN: count},
        rows=rows,
        ontologies=releases,
        name="toy",
        seed=0,
        frame=FRAME,
        spec=spec,
        steps=steps,
    )[WOMEN]


def _added(name: str, releases: Mapping[str, Ontology], rows: Sequence[FieldMapping]) -> str:
    """The digest of the rows arm `name` adds, wrapped as `run_direct` wraps it."""
    arm: Any = DirectArm(
        rows, releases, name=name, budget=3, sink=None, dataset="toy", spec=DIRECT_ARMS[name]
    )
    if name in WRAPPERS:
        arm = WRAPPERS[name](arm, unmapped(rows, frame=FRAME))
    request = Request(quota={WOMEN: 200, MEN: 50}, strata=Strata.CELL, seed=0, frame=FRAME)
    return digest(arm(TRAIN, request).added)


class _Recorded:
    """A generator whose uniforms are kept, and which has no other draw."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.taken: list[float] = []

    def random(self) -> float:
        self.taken.append(float(self._rng.random()))
        return self.taken[-1]


def _concepts(
    spec: DrawSpec,
    releases: Mapping[str, Ontology],
    rows: Sequence[FieldMapping] = ROWS,
    count: int = 300,
    read: list[Sources] | None = None,
) -> tuple[list[set[str]], list[list[float]]]:
    """Each record's drawn concepts before any field is read, with the uniforms it took.

    Record `k` draws from its own generator, seeded by `k`, at every spec. `read`, when given, takes
    the one cell's `Sources`.
    """
    drawn: list[set[str]] = []
    taken: list[list[float]] = []
    real: Any = _Plan._concepts

    def recorded(self: _Plan, sources: Sources, _rng: object) -> set[str]:
        if read is not None and not read:
            read.append(sources)
        stream = _Recorded(len(drawn))
        present = real(self, sources, stream)
        drawn.append(set(present))
        taken.append(stream.taken)
        return present

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_Plan, "_concepts", recorded)
        _draws(spec, releases, rows, count=count)
    return drawn, taken


# The groups the mapping rows hold.


def _threshold(concept: str, value: float) -> FieldMapping:
    return FieldMapping((AtLeast("d", value),), concept, concept, "test", "test")


@pytest.mark.parametrize(
    ("rows", "drawn", "overlap"),
    [
        ((row(E1, "d", 1), row(E2, "d", 2, 3)), (Group("d", (E1, E2)),), ()),
        ((row(E1, "d", 1), row(E1, "d", 4), row(E2, "d", 2)), (Group("d", (E1, E2)),), ()),
        ((row(E1, "d", 1, 2), row(E2, "d", 2, 3)), (), ("d",)),
        ((row(E1, "d", 1), row(E2, "d", 1)), (), ("d",)),
        ((row(E1, "d", 1), row(E2, "d", 1, 2)), (), ("d",)),
        ((row(E1, "d", 1), row(E2, "d", 2), row(E2, "a", 1)), (), ()),
        (
            (row(E1, "d", 1), row(E2, "d", 2), row(E3, "d", 3), row(E3, "a", 1)),
            (Group("d", (E1, E2)),),
            (),
        ),
        (
            (
                row(E1, "d", 1),
                FieldMapping(
                    (Codes("d", frozenset({2})), Codes("a", frozenset({1}))), E2, E2, "t", "t"
                ),
            ),
            (),
            (),
        ),
        ((_threshold(E1, 5.0), _threshold(E2, 2.0)), (), ()),
        ((row(E1, "d", 6), _threshold(E2, 5.0)), (), ()),
        ((row(E1, "d", 6), row(E2, "d", 2), _threshold(E2, 5.0)), (), ()),
        (
            (row(E1, "d", 1), row(E2, "d", 2), _threshold(E3, 5.0)),
            (Group("d", (E1, E2)),),
            (),
        ),
        ((row(E1, "d", 1), row(E2, "a", 1)), (), ()),
        (
            (row(E1, "d", 1), row(OTHER, "a", 1), row(E2, "d", 2), row(B, "a", 0)),
            (Group("a", (B, OTHER)), Group("d", (E1, E2))),
            (),
        ),
    ],
    ids=[
        *("disjoint", "two-rows", "overlapping", "equal", "nested", "second-field"),
        *("third-reads-a-second-field", "two-clauses", "thresholds", "code-beside-a-threshold"),
        *("code-or-a-threshold", "codes-beside-a-threshold", "two-fields", "two-groups"),
    ],
)
def test_the_groups_rows_hold(rows, drawn, overlap):
    order = sorted({one.concept for one in rows})
    assert exclusive_groups(order, rows) == Exclusive(drawn, overlap=overlap)


def test_an_overlap_leaves_the_whole_field_ungrouped():
    """`E3` and `E4` share a code, so a draw of `E1` and `E2` alone would still collide."""
    rows = (row(E1, "d", 1), row(E2, "d", 2), row(E3, "d", 3, 4), row(E4, "d", 4, 5))
    assert exclusive_groups((E1, E2, E3, E4), rows) == Exclusive(overlap=("d",))


def _plan(
    rows: Sequence[FieldMapping], releases: Mapping[str, Ontology], spec: DrawSpec = ON
) -> ReducedHierarchy:
    hierarchy = plan_hierarchy(rows, releases, FRAME, spec)
    assert isinstance(hierarchy, ReducedHierarchy)
    return hierarchy


def test_a_kept_pairs_broad_side_leaves_its_group(caplog):
    """`E1` is over `OTHER`, so its chance depends on `OTHER`'s and `d` is no one category."""
    releases = _releases((OTHER, E1))
    found = _plan(ROWS, releases).exclusive
    assert (found.drawn, found.left) == ((), (Group("d", SIX),))
    caplog.set_level(logging.INFO)
    ours = _draws(ON, releases, count=50)
    (pairs,) = [m for m in caplog.messages if m.startswith("pairs ")]
    assert " exclusive=0 " in pairs
    assert "left_fields" not in pairs
    (line,) = _exclusive_lines(caplog)
    assert line.endswith(" drawn_fields=- left_fields=d overlap_fields=-")
    assert ours == _draws(OFF, releases, count=50)
    # The draw with no hierarchy reads no pair, so `d` is a category there.
    nohier = plan_exclusive(ROWS, releases, FRAME, DIRECT_ARMS[DRAW_NOHIER_ARM])
    assert (nohier.drawn, nohier.left) == ((Group("d", SIX),), ())


def test_a_dropped_pairs_broad_side_keeps_its_group():
    """Both sides read `d` on disjoint codes, so no record shows the pair and it is dropped."""
    hierarchy = _plan(ROWS, _releases((E1, E2)))
    assert hierarchy.selection.dropped == ((E1, E2),)
    assert hierarchy.exclusive.drawn == (Group("d", SIX),)
    assert not hierarchy.draws


def test_a_spec_without_exclusive_plans_no_group():
    for name in (DRAW_NOEXCLUSIVE_ARM, DRAW_BASE_ARM, DIRECT_ARM):
        assert plan_exclusive(ROWS, FLAT, FRAME, DIRECT_ARMS[name]) == NO_GROUPS


# The one draw.


EVEN: Final = {**dict.fromkeys(SIX, 0.125), B: 0.25, OTHER: 0.5}


def test_a_uniform_places_one_concept_or_none():
    (group,) = _plan(ROWS, FLAT).exclusive.drawn
    category = group.category(EVEN)
    assert category.edges == (0.125, 0.25, 0.375, 0.5, 0.625, 0.75)
    below, first = np.nextafter(0.125, 0), 0.125
    assert [category.drawn(E1, u) for u in (0.0, below, first, 0.74)] == [*({E1}, {E1}, {E2}, {E6})]
    assert category.drawn(E1, 0.75) == category.drawn(E1, 0.999) == frozenset()
    assert category.drawn(E2, 0.0) == frozenset(), "only the first concept's uniform is read"


def test_shares_summing_above_one_are_normalised():
    group = Group("d", (E1, E2, E3))
    share = {E1: 0.75, E2: 0.5, E3: 0.25, B: 0.5}
    assert group.chances(share) == (F(1, 2), F(1, 3), F(1, 6))
    category = group.category(share)
    assert [F(edge) for edge in category.edges] == [F(1, 2), F(float(F(5, 6))), 1]
    assert category.drawn(E1, np.nextafter(1.0, 0.0)) == {E3}
    groups = exclusive_groups((E1, E2, E3), SIX_ROWS[:3])
    assert groups.kept(share) == {E1: F(1, 2), E2: F(1, 3), E3: F(1, 6), B: 0.5}
    assert groups.kept(EVEN) is EVEN, "a group within 1 keeps every share as it is"


def test_every_group_above_one_is_normalised():
    groups = Exclusive((Group("a", (OTHER, SIDE)), Group("d", (E1, E2))))
    share = dict.fromkeys((OTHER, SIDE, E1, E2), 0.75)
    assert groups.kept(share) == dict.fromkeys(share, F(1, 2))


def test_a_traced_chance_is_the_normalised_one():
    facts = Exclusive((Group("d", (E1, E2, E3)),)).facts({E1: 0.75, E2: 0.5, E3: 0.25})
    assert facts == {
        one: {"field": "d", "placed_by": E1, "chance": chance}
        for one, chance in ((E1, 1 / 2), (E2, 1 / 3), (E3, 1 / 6))
    }


@pytest.mark.parametrize("name", [DRAW_ARM, DRAW_NOHIER_ARM, DRAW_NOFLOOR_ARM, DRAW_NOCOHERENT_ARM])
@pytest.mark.parametrize("releases", [FLAT, PAIRED], ids=["plain-loop", "hierarchy"])
def test_no_row_draws_two_and_each_keeps_its_share(name, releases):
    """Each of the seven codes is a seventh of the cell and its label group."""
    drawn, _ = _concepts(DIRECT_ARMS[name], releases, count=7000)
    held = [one & set(SIX) for one in drawn]
    assert max(map(len, held)) == 1
    counts = Counter(concept for one in held for concept in one)
    for concept in SIX:
        assert counts[concept] / 7000 == pytest.approx(1 / 7, abs=0.02)
    assert sum(not one for one in held) / 7000 == pytest.approx(1 / 7, abs=0.02)


@pytest.mark.parametrize("releases", [FLAT, PAIRED], ids=["plain-loop", "hierarchy"])
def test_each_path_draws_collisions_without_exclusive(releases):
    drawn, _ = _concepts(OFF, releases)
    assert max(len(one & set(SIX)) for one in drawn) > 1


@pytest.mark.parametrize("pairs", [(), ((SIDE, TOP),)], ids=["plain-loop", "hierarchy"])
def test_a_concept_outside_the_group_reads_its_uniform_without_exclusive(pairs):
    """One uniform per concept in the one order, and the first of the group's places the group."""
    rows = (*ROWS, row(SIDE, "a", 1), row(TOP, "c", 1))
    order = sorted({one.concept for one in rows})
    (on, taken), (off, alone) = (_concepts(spec, _releases(*pairs), rows) for spec in (ON, OFF))
    assert taken == alone
    assert {len(one) for one in taken} == {len(order)}
    outside = set(order) - set(SIX)
    assert [one & outside for one in on] == [one & outside for one in off]
    for uniforms, present in zip(taken, on, strict=True):
        place = int(uniforms[order.index(E1)] * 7)
        assert present & set(SIX) == ({SIX[place]} if place < 6 else set())


# `P` over exclusive narrow concepts.


type Joint = dict[frozenset[str], Fraction]


def _joint(
    hierarchy: ReducedHierarchy, share: Mapping[str, float], parts: Mapping[str, Part]
) -> Joint:
    """Every set of concepts the draw can record, with its chance: each group one category."""
    states: Joint = {frozenset(): F(1)}
    members: set[str] = set()
    for group in hierarchy.exclusive.drawn:
        members |= set(group.concepts)
        chances = dict(zip(group.concepts, group.chances(share), strict=True))
        ways = [(frozenset({one}), chance) for one, chance in chances.items()]
        ways.append((frozenset(), 1 - sum(chances.values(), F(0))))
        states = {s | way: w * chance for s, w in states.items() for way, chance in ways}
    for concept in (one for one in hierarchy.decided if one not in members):
        narrow = {n for n, b in hierarchy.pairs if b == concept}
        part = parts.get(concept)
        grown: Joint = {}
        for state, weight in states.items():
            if part is None:
                chance = F(share[concept])
            elif part.complement is None or not narrow.isdisjoint(state):
                chance = F(part.conditional)
            else:
                chance = F(part.complement)
            for after, held in ((state | {concept}, chance), (state, 1 - chance)):
                grown[after] = grown.get(after, F(0)) + weight * held
        states = grown
    assert sum(states.values()) == 1
    return states


def _any(joint: Joint, concepts: Iterable[str]) -> Fraction:
    return sum((w for s, w in joint.items() if not s.isdisjoint(concepts)), F(0))


def _parts(hierarchy: ReducedHierarchy, share: Mapping[str, float]) -> dict[str, Part]:
    """The parts where 4 of 8 records showing a broad concept's narrow ones show it too."""
    holders = dict.fromkeys(hierarchy.order, 8)
    both = dict.fromkeys(hierarchy.pairs, 4)
    several = dict.fromkeys(hierarchy.several, AnyNarrow(4, 8))
    cell, group = (Observed(name, 8, holders, both, several) for name in ("cell", "group"))
    return hierarchy.at(cell, group, share)


def test_p_over_one_group_is_the_sum():
    hierarchy = _plan(ROWS, PAIRED)
    share = {**EVEN, E1: 0.125, E2: 0.25}
    parts = _parts(hierarchy, share)
    part = parts[B]
    assert isinstance(part, SeveralPart)
    assert (part.given, part.shared, hierarchy.shared) == ((E1, E2), False, ())
    assert F(part.any_share) == F(3, 8), "the product gives 11/32"
    lacking = partial(absent, graph=hierarchy.graph, parts=parts, share=share, memo={})
    assert lacking(frozenset({E1, E2})) == F(5, 8)
    joint = _joint(hierarchy, share, parts)
    assert _any(joint, {E1, E2}) == F(3, 8)
    assert float(_any(joint, {B})) == pytest.approx(0.25, rel=1e-12), "the cap keeps B's share"


def test_the_sampler_draws_the_enumerated_joint():
    """A record drawing `E1` or `E2` draws `B` given it: 2/7 of records, where the data hold `B`."""
    hierarchy, read = _plan(ROWS, PAIRED), list[Sources]()
    drawn, _ = _concepts(ON, PAIRED, count=7000, read=read)
    (sources,) = read
    part = sources.pairs[B]
    assert isinstance(part, SeveralPart)
    assert (part.conditional, part.complement) == (1.0, pytest.approx(0, abs=1e-12))
    joint = _joint(hierarchy, sources.share, sources.pairs)
    counts = Counter(frozenset(one) for one in drawn)
    assert counts.keys() <= joint.keys()
    for state, weight in joint.items():
        assert counts[state] / 7000 == pytest.approx(float(weight), abs=0.015), sorted(state)
    given = [B in one for one in drawn if one & {E1, E2}]
    neither = [B in one for one in drawn if not one & {E1, E2}]
    assert sum(B in one for one in drawn) / 7000 == pytest.approx(2 / 7, abs=0.02)
    assert sum(given) / len(given) == part.conditional
    assert sum(neither) / len(neither) == pytest.approx(part.complement, abs=1e-12)


@pytest.mark.parametrize("second", [30, 31], ids=["at-one", "rounded-below-one"])
def test_narrow_concepts_that_fill_a_group_leave_p_at_one(second):
    """`E1` and `E2` hold every code of `d`, so some narrow concept is present in every record.

    `B` is then drawn at its conditional and never capped. With 31 records of `E2` the float shares
    sum to just under 1, which is read as 1 all the same; with 30 they sum to no less than 1.
    """
    rows = (row(E1, "d", 1), row(E2, "d", 2), row(B, "b", 1))
    hierarchy = _plan(rows, PAIRED)
    records = (20 + second, 340)
    share = {
        one: SharePart(records[0], mine / records[0], theirs / records[1]).share
        for one, mine, theirs in ((E1, 20, 147), (E2, second, 193), (B, 0, 0))
    }
    total = F(share[E1]) + F(share[E2])
    assert (total < 1) == (second == 31)
    assert abs(1 - total) <= ROUNDING
    given = ((E1, E2), B)
    cell, group = (
        Observed(name, held, {E1: first, E2: held - first, B: 0}, {}, {given: AnyNarrow(0, held)})
        for name, held, first in (("cell", records[0], 20), ("group", records[1], 147))
    )
    part = hierarchy.at(cell, group, share)[B]
    assert isinstance(part, SeveralPart)
    assert (part.any_share, part.complement, part.capped) == (1.0, None, False)
    assert F(part.conditional) == F(float(F(20, records[0] + 40)))


@pytest.mark.parametrize(
    ("rows", "spec"),
    [
        ((row(E1, "d", 1), row(OTHER, "a", 1), row(B, "b", 1)), ON),
        ((row(E1, "d", 1), row(E2, "d", 2), row(B, "b", 1)), OFF),
    ],
    ids=["no-group", "group-without-exclusive"],
)
def test_independent_narrow_concepts_near_one_keep_their_p(rows, spec):
    """Two shares of `1 - 2**-26` leave `P` at `1 - 2**-52`, a product and no sum of rounded shares.

    The part is the one `e1aef6088` computes for `bko-draw`, whose spec had no `exclusive`.
    """
    other = rows[1].concept
    hierarchy = _plan(rows, _releases((E1, B), (other, B)), spec)
    assert hierarchy.exclusive.drawn == ()
    part = _parts(hierarchy, {E1: 1 - 2**-26, other: 1 - 2**-26, B: 0.5})[B]
    assert part == SeveralPart(
        given=(E1, other),
        both=14.0,
        narrow=28.0,
        any_share=0.9999999999999998,
        pseudo=20.0,
        conditional=0.5000000000000001,
        complement=0.0,
        capped=True,
    )


def test_a_filled_group_further_from_one_than_rounding_keeps_its_p():
    """The shares sum to `1 - 2**-49`, twice `ROUNDING` below 1, so the part is capped as elsewhere.

    The cap is `s_B / P`, at complement 0.
    """
    hierarchy = _plan((row(E1, "d", 1), row(E2, "d", 2), row(B, "b", 1)), PAIRED)
    part = _parts(hierarchy, {E1: 0.5, E2: 0.5 - 2**-49, B: 0.5})[B]
    assert part == SeveralPart(
        given=(E1, E2),
        both=14.0,
        narrow=28.0,
        any_share=0.9999999999999982,
        pseudo=20.0,
        conditional=0.5000000000000009,
        complement=0.0,
        capped=True,
    )


def test_a_filled_group_beside_an_independent_concept_leaves_p_at_one():
    """One narrow concept of a category is enough for its sum's rounding to reach `P`."""
    hierarchy = _plan(ROWS, _releases((E1, B), (E2, B), (OTHER, B)))
    share = {**dict.fromkeys(SIX, 0.0), E1: 0.5, E2: 0.5 - 2**-52, OTHER: 0.25, B: 0.5}
    part = _parts(hierarchy, share)[B]
    assert isinstance(part, SeveralPart)
    assert (part.any_share, part.complement, part.capped) == (1.0, None, False)


def filled(hierarchy: ReducedHierarchy) -> set[tuple[str, str]]:
    """Each broad concept that reaches every concept of a category, with the category's field."""
    return {
        (broad, group.field)
        for broad in hierarchy.graph.narrow
        for group in hierarchy.exclusive.drawn
        if hierarchy.graph.reach[broad].issuperset(group.concepts)
    }


def test_a_category_is_filled_through_intermediate_concepts():
    """`TOP` reaches `E1` through `SIDE` and `E2` through `B`; neither of its narrow ones is either.

    With a third concept of `d` under none of them, no broad concept fills the category.
    """
    rows = (row(E1, "d", 1), row(E2, "d", 2), row(SIDE, "a", 1), row(B, "b", 1), row(TOP, "c", 1))
    releases = _releases((E1, SIDE), (E2, B), (SIDE, TOP), (B, TOP))
    hierarchy = _plan(rows, releases)
    assert hierarchy.graph.narrow[TOP] == (B, SIDE)
    assert filled(hierarchy) == {(TOP, "d")}
    assert filled(_plan((*rows, row(E3, "d", 3)), releases)) == set()
    direct = _plan((row(E1, "d", 1), row(E2, "d", 2), row(B, "b", 1)), PAIRED)
    assert filled(direct) == {(B, "d")}


def test_p_over_two_groups_is_read_apart():
    """`1 - (1 - 3/8)(1 - 1/2)`: the two categories read a uniform each."""
    rows = (*SIX_ROWS, row(OTHER, "a", 0), row(SIDE, "a", 1), row(B, "b", 1))
    hierarchy = _plan(rows, _releases(*((one, B) for one in (E1, E2, OTHER, SIDE))))
    assert [group.field for group in hierarchy.exclusive.drawn] == ["a", "d"]
    share = {**dict.fromkeys(SIX, 0.125), E2: 0.25, OTHER: 0.25, SIDE: 0.25, B: 0.75}
    parts = _parts(hierarchy, share)
    part = parts[B]
    assert isinstance(part, SeveralPart)
    assert F(part.any_share) == F(11, 16) == _any(_joint(hierarchy, share, parts), part.given)


def test_p_composes_a_group_with_an_independent_concept():
    """`1 - (1 - 3/8)(1 - 1/2)`."""
    hierarchy = _plan(ROWS, _releases((E1, B), (E2, B), (OTHER, B)))
    share = {**EVEN, E1: 0.125, E2: 0.25, B: 0.75}
    parts = _parts(hierarchy, share)
    part = parts[B]
    assert isinstance(part, SeveralPart)
    assert F(part.any_share) == F(11, 16) == _any(_joint(hierarchy, share, parts), part.given)
    assert part.given == (E1, E2, OTHER)


def test_p_over_two_broad_concepts_that_read_one_group():
    """`SIDE` over `E1` and `B` over `E2` share no descendant and are dependent all the same."""
    rows = (*SIX_ROWS, row(SIDE, "a", 1), row(B, "b", 1), row(TOP, "c", 1))
    hierarchy = _plan(rows, _releases((E1, SIDE), (E2, B), (SIDE, TOP), (B, TOP)))
    share = {**dict.fromkeys(SIX, 0.15), B: 0.4, SIDE: 0.3, TOP: 0.5}
    parts = _parts(hierarchy, share)
    joint = _joint(hierarchy, share, parts)
    part = parts[TOP]
    assert isinstance(part, SeveralPart)
    assert part.given == (B, SIDE)
    assert not part.shared
    exact = _any(joint, {B, SIDE})
    assert part.any_share == pytest.approx(float(exact), rel=1e-12)
    product = 1 - (1 - _any(joint, {B})) * (1 - _any(joint, {SIDE}))
    assert abs(exact - product) > F(1, 1000)
    assert float(_any(joint, {TOP})) == pytest.approx(0.5, rel=1e-12)


def test_p_reads_normalised_shares():
    """Four shares of 1/2 sum to 2, so each is drawn at 1/4 and two of them at 1/2."""
    share = {**dict.fromkeys(SIX, 0.0), **dict.fromkeys((E1, E2, E3, E4), 0.5), B: 0.5, OTHER: 0.5}
    hierarchy = _plan(ROWS, PAIRED)
    part = _parts(hierarchy, share)[B]
    assert isinstance(part, SeveralPart)
    assert F(part.any_share) == F(1, 2)
    one = _plan(ROWS, _releases((E1, B)))
    parts = _parts(one, share)
    joint = _joint(one, share, parts)
    assert _any(joint, {E1}) == F(1, 4)
    assert float(_any(joint, {B})) == pytest.approx(0.5, rel=1e-12)


def test_a_group_opens_no_set_of_its_own():
    """`MAX_SETS` bounds the sets a chance is read over, and one category is read at once."""
    hierarchy = _plan(ROWS, _releases(*((one, B) for one in SIX)))
    assert count_sets(hierarchy.graph) == 1


# `sample` end to end.


@pytest.mark.parametrize("releases", [FLAT, PAIRED], ids=["plain-loop", "hierarchy"])
def test_an_exclusive_draw_never_widens_to_nearest(releases):
    """Every single code of `d` has a donor in the cell, and no record shows two of them."""
    with_it, without = Counter[str](), Counter[str]()
    drawn = _draws(ON, releases, steps=with_it)
    _draws(OFF, releases, steps=without)
    assert with_it["nearest"] == 0 < without["nearest"]
    assert all(
        (draw.record["d"] == SIX.index(one) + 1) if (one := _one(draw)) else draw.record["d"] == 0
        for draw in drawn
    )


def _one(draw: Draw) -> str | None:
    return next(iter(draw.concepts & set(SIX)), None)


def test_noexclusive_differs_on_a_group_alone():
    bare = (row(E1, "d", 1), row(OTHER, "a", 1), row(B, "b", 1))
    for releases in (FLAT, _releases((E1, B))):
        assert _added(DRAW_ARM, releases, ROWS) != _added(DRAW_NOEXCLUSIVE_ARM, releases, ROWS)
        assert _added(DRAW_ARM, releases, bare) == _added(DRAW_NOEXCLUSIVE_ARM, releases, bare)


DIRECT_DIGEST: Final = "915957733a2fa9edb0e4dbe1aa37a79ff22565fda48ae0f1381ad79a291396c8"
"""`bko-direct`'s added rows on `PAIRED` at `e1aef6088`, whose spec has no `exclusive`."""

APART_DIGESTS: Final = {
    "flat": "27bc147a46ce6755cf2a88b1ad42474c77dde778e2415ce1e08fbb966e51895a",
    "paired": "be5ffbd5c143c2044aa47a151438d5425f8514e51cb085912bdb700b81e70e59",
}
"""`bko-draw`'s added rows at `e1aef6088`, whose draw holds no category."""

EXCLUSIVE_DIGESTS: Final = {
    "flat": "9ebd8577467dcfb2698787b851606b2eee8d25f2764f0d251d3c561a570a4120",
    "paired": "f14c7b2b5c12f6da63bfe74960dcebe85871ccfb96754ea34a9489de3d216161",
}
"""`bko-draw`'s added rows, `d` drawn as one category."""


def test_bko_direct_and_base_keep_their_bytes_on_a_group():
    assert DIRECT_ARMS[DRAW_BASE_ARM] == DEFAULT_SPEC
    assert _added(DIRECT_ARM, PAIRED, ROWS) == DIRECT_DIGEST
    assert _added(DRAW_BASE_ARM, PAIRED, ROWS) == DIRECT_DIGEST


@pytest.mark.parametrize(("name", "releases"), [("flat", FLAT), ("paired", PAIRED)])
def test_the_draws_bytes_on_a_group_are_pinned(name, releases):
    assert _added(DRAW_NOEXCLUSIVE_ARM, releases, ROWS) == APART_DIGESTS[name]
    assert _added(DRAW_ARM, releases, ROWS) == EXCLUSIVE_DIGESTS[name]


def test_the_pairs_line_counts_the_groups(caplog):
    caplog.set_level(logging.INFO)
    _draws(ON, PAIRED, count=1)
    _draws(OFF, PAIRED, count=1)
    on, off = (m for m in caplog.messages if m.startswith("pairs "))
    assert on.startswith("pairs arm=- holdout=-1 fill=none key=<50/female/1 kept=2 dropped=0 ")
    assert " capped=0 exclusive=1 several_concepts=" in on
    assert " capped=0 exclusive=0 several_concepts=" in off


def _exclusive_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("exclusive ")]


OVERLAPPING: Final = (*ROWS, row(SIDE, "c", 1), row(TOP, "c", 1, 2))
"""`ROWS` with two concepts of `c` that share a code."""


@pytest.mark.parametrize("name", [DRAW_ARM, DRAW_NOHIER_ARM, DRAW_NOFLOOR_ARM, DRAW_NOCOHERENT_ARM])
@pytest.mark.parametrize("releases", [FLAT, PAIRED], ids=["no-pair", "pair"])
def test_each_exclusive_arm_logs_its_fields_once_per_cell(name, releases, caplog):
    caplog.set_level(logging.INFO)
    drawn = sample(
        TRAIN,
        {WOMEN: 1, MEN: 1},
        rows=OVERLAPPING,
        ontologies=releases,
        name="toy",
        seed=0,
        frame=FRAME,
        tag=(3, "gap"),
        spec=DIRECT_ARMS[name],
        arm=name,
    )
    assert len(drawn) == 2
    assert [
        (one.name, one.levelname, one.getMessage())
        for one in caplog.records
        if one.getMessage().startswith("exclusive")
    ] == [
        (
            "bko.generate.exclusive",
            "INFO",
            (
                f"exclusive arm={name} holdout=3 fill=gap key=<50/{sex}/1 drawn_fields=d"
                " left_fields=- overlap_fields=c"
            ),
        )
        for sex in ("female", "male")
    ]


def test_an_arm_with_no_group_logs_the_line_and_one_without_exclusive_none(caplog):
    caplog.set_level(logging.INFO)
    bare = (row(E1, "d", 1), row(OTHER, "a", 1), row(B, "b", 1))
    _draws(DIRECT_ARMS[DRAW_NOHIER_ARM], rows=bare, count=1)
    (line,) = _exclusive_lines(caplog)
    assert line == (
        "exclusive arm=- holdout=-1 fill=none key=<50/female/1 drawn_fields=- left_fields=-"
        " overlap_fields=-"
    )
    caplog.clear()
    for name in (DRAW_NOEXCLUSIVE_ARM, DRAW_BASE_ARM, DIRECT_ARM):
        _draws(DIRECT_ARMS[name], PAIRED, count=1)
    assert not _exclusive_lines(caplog)


def test_a_group_summing_above_one_by_more_than_rounding_warns(caplog):
    """Disjoint codes counted over the same records sum to 1 at most but for rounding."""
    groups = Exclusive((Group("a", (OTHER, SIDE)), Group("d", (E1, E2))))
    at_bound = {E1: 0.5, E2: 0.5 + float(ROUNDING)}
    share = {OTHER: 0.5, SIDE: 0.5, **at_bound}
    caplog.set_level(logging.WARNING)
    groups.log(DRAW_ARM, 3, "gap", WOMEN, share)
    assert groups.kept(share)[E1] < F(1, 2), "normalised with no warning"
    assert not caplog.messages
    share |= {E1: 0.75, E2: 0.5}
    groups.log(DRAW_ARM, 3, "gap", WOMEN, share)
    assert [(one.name, one.levelname, one.getMessage()) for one in caplog.records] == [
        (
            "bko.generate.exclusive",
            "WARNING",
            "exclusive_sum arm=bko-draw holdout=3 fill=gap key=<50/female/1 field=d sum=1.25",
        )
    ]
    assert groups.kept(share) == {OTHER: 0.5, SIDE: 0.5, E1: F(3, 5), E2: F(2, 5)}


# The spec field.


def test_the_spec_field():
    spec = DrawSpec(exclusive=True)
    assert spec.params() == {"exclusive": True}
    assert spec.tokens() == " exclusive=true"
    assert list(DEFAULT_SPEC.values())[-1] == "exclusive"
    assert "exclusive" not in OFF.params()


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"mapped": False}, "exclusive needs the mapping table and presence shares"),
        ({"presence": Presence.LOGIC}, "exclusive needs the mapping table and presence shares"),
        ({"hierarchy": 20.0}, "exclusive beside a conditional is_a draw needs reduced"),
        ({"closed": True}, "exclusive beside a conditional is_a draw needs reduced"),
        ({"tree": True}, "tree draws each tree field as one leaf, so it takes no exclusive"),
    ],
)
def test_exclusive_is_refused_where_no_draw_reads_it(changes, says):
    with pytest.raises(ValueError, match=says):
        DrawSpec(**changes, exclusive=True)
