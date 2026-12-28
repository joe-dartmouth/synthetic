"""`bko-draw`'s pairs, its any-narrow counts and its capped union draw.

A broad concept is drawn given whether any of its narrow concepts is present
(`bko.generate.reduced_hierarchy`). The hand cell holds ten records split over two narrow concepts
and their broad one, and its label group is four copies of it, so each weight is worked by hand at
`GROUP_WEIGHT` 20.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Final

import pandas as pd
import pytest

from bko.datasets.cells import cell_keys
from bko.datasets.uci import UCI_FRAME
from bko.gaps.errors import GapError
from bko.gaps.observe import AnyNarrow, Cell, Observed, Several, observe_records, record_cells
from bko.generate.donors import _label_groups, label_group
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.hierarchy import Hierarchy, PairPart
from bko.generate.reduced_hierarchy import (
    ReducedHierarchy,
    Selection,
    SeveralPart,
    draw_present,
    hierarchy_for,
    one_field_disjoint,
    selected_pairs,
    transitive_reduction,
)
from bko.ontology.schema import AtLeast, FieldMapping
from bko.ontology.terms import Ontology, Term
from tests._contradiction_fixtures import NAME, OM1, YM1, YW0, YW1, row
from tests._validate_fixtures import planted
from tests.test_generate_direct import frame


A: Final = "HP:9100001"
B: Final = "HP:9100002"
C: Final = "HP:9100003"
D: Final = "HP:9100004"


def _threshold(concept: str, field: str, value: float) -> FieldMapping:
    return FieldMapping((AtLeast(field, value),), concept, concept, "test", "test")


def _joint(first: FieldMapping, second: FieldMapping) -> FieldMapping:
    """`first`'s concept read by both rows' clauses at once."""
    return FieldMapping((*first.when, *second.when), first.concept, first.concept, "test", "test")


def test_one_field_disjoint_pair_is_dropped():
    rows = (row(A, "cp", 1), row(B, "cp", 2, 3))
    assert one_field_disjoint(A, B, rows)
    assert one_field_disjoint(A, B, (*rows, row(B, "cp", 4), row(C, "cp", 1)))
    assert selected_pairs([(A, B)], rows) == Selection(kept=(), dropped=((A, B),), implied=())
    assert not one_field_disjoint(A, B, (row(A, "cp", 1), row(B, "cp", 2), row(B, "cp", 1)))


def test_kept_pair_two_fields():
    rows = (row(A, "cp", 1), row(B, "exang", 1))
    assert not one_field_disjoint(A, B, rows)
    assert selected_pairs([(A, B)], rows) == Selection(kept=((A, B),), dropped=(), implied=())


def test_kept_pair_overlapping_codes():
    assert not one_field_disjoint(A, B, (row(A, "cp", 1, 2), row(B, "cp", 2, 3)))


@pytest.mark.parametrize(
    "second",
    [
        row(A, "exang", 1),
        row(B, "exang", 1),
        _joint(row(A, "cp", 4), row(A, "exang", 1)),
        _threshold(B, "chol", 240.0),
        FieldMapping((), A, A, "test", "test"),
    ],
    ids=["narrow", "broad", "two-clauses", "threshold", "no-clause"],
)
def test_kept_pair_second_field(second):
    assert not one_field_disjoint(A, B, (row(A, "cp", 1), row(B, "cp", 2), second))


def test_a_threshold_on_one_field_keeps_the_pair():
    rows = (_threshold(A, "chol", 300.0), _threshold(B, "chol", 200.0))
    assert not one_field_disjoint(A, B, rows)


@pytest.mark.parametrize(
    ("pairs", "kept"),
    [
        ([(A, B), (B, C), (A, C)], ((A, B), (B, C))),
        ([(A, B), (A, C), (B, D), (C, D), (A, D)], ((A, B), (A, C), (B, D), (C, D))),
        ([(A, B), (B, C), (C, D), (A, C), (A, D), (B, D)], ((A, B), (B, C), (C, D))),
        ([], ()),
    ],
    ids=["chain", "diamond", "long-chain", "none"],
)
def test_transitive_reduction(pairs, kept):
    assert transitive_reduction(pairs) == kept
    assert transitive_reduction(reversed(pairs)) == kept


def test_transitive_reduction_refuses_a_cycle():
    """Every pair of a cycle is implied by the others, so a reduction would drop them all."""
    with pytest.raises(ValueError, match="hold a cycle"):
        transitive_reduction([(A, B), (B, C), (C, A), (A, C), (B, A), (C, B)])


def test_drop_precedes_reduction():
    pairs = [(A, B), (A, C), (B, C)]
    rows = (row(A, "cp", 1), row(B, "cp", 2), row(C, "exang", 1))
    found = selected_pairs(pairs, rows)
    assert found == Selection(kept=((A, C), (B, C)), dropped=((A, B),), implied=())
    joined = (row(A, "restecg", 1), *rows[1:])
    assert selected_pairs(pairs, joined) == Selection(((A, B), (B, C)), (), ((A, C),))


N1: Final = "HP:9200001"
N2: Final = "HP:9200002"
BROAD: Final = "HP:9200009"
UNION: Final = ((N1, N2), BROAD)

HAND_ROWS: Final = (row(N1, "cp", 1), row(N2, "ca", 1), row(BROAD, "exang", 1))
"""Two narrow concepts and their broad one, each on its own field."""

SHOWN: Final = (
    ({"cp": 1, "ca": 1, "exang": 1},)
    + ({"cp": 1, "ca": 0, "exang": 1},) * 2
    + ({"cp": 4, "ca": 1, "exang": 0},)
    + ({"cp": 1, "ca": 0, "exang": 0},)
    + ({"cp": 4, "ca": 0, "exang": 1},)
    + ({"cp": 4, "ca": 0, "exang": 0},) * 4
)
"""The hand cell's ten records: N1+N2+B 1, N1+B 2, N2 1, N1 1, B 1, none 4."""

_AGE_SEX: Final[Mapping[Cell, tuple[int, int]]] = {
    YW1: (40, 0),
    YM1: (40, 1),
    OM1: (63, 1),
    YW0: (40, 0),
}


def train_of(cells: Mapping[Cell, Sequence[Mapping[str, int]]]) -> pd.DataFrame:
    """One record per entry of each cell, holding its fields over `planted`'s."""
    return frame(
        [
            planted(age=_AGE_SEX[cell][0], sex=_AGE_SEX[cell][1], target=int(cell[2]), **fields)
            for cell, records in cells.items()
            for fields in records
        ]
    )


HAND: Final = train_of({YW1: SHOWN, YM1: SHOWN, OM1: SHOWN * 2, YW0: SHOWN})
"""The hand cell is `YW1`; its label group holds four copies of it."""


def test_any_narrow_counts_a_record_once():
    axes = UCI_FRAME.cell_axes
    cells = record_cells(HAND, HAND_ROWS, name=NAME, axes=axes, several=[UNION])
    assert cells.each[YW1].observed.several == {UNION: AnyNarrow(both=3, held=5)}
    assert cells.whole.several == {UNION: AnyNarrow(both=15, held=25)}
    group = label_group(HAND, 1, HAND_ROWS, name=NAME, frame=UCI_FRAME, several=[UNION])
    assert group.several == {UNION: AnyNarrow(both=12, held=20)}
    keys = cell_keys(HAND, axes=axes)
    groups = _label_groups(HAND, keys, {1}, HAND_ROWS, NAME, UCI_FRAME, several=[UNION])
    assert groups[1].observed.several == {UNION: AnyNarrow(both=12, held=20)}


def test_existing_observed_both_unchanged():
    pairs = [(N1, BROAD), (N2, BROAD)]
    plain = observe_records(HAND, HAND_ROWS, name=NAME, pairs=pairs)
    found = observe_records(HAND, HAND_ROWS, name=NAME, pairs=pairs, several=[UNION])
    assert plain.several == {}
    assert found.both == plain.both == {(N1, BROAD): 15, (N2, BROAD): 5}
    assert found.holders == plain.holders == {N1: 20, N2: 10, BROAD: 20}


@pytest.mark.parametrize(
    ("counts", "says"),
    [
        ({((N1, "x"), BROAD): AnyNarrow(0, 1)}, "name concepts it holds no count for: x"),
        (
            {UNION: AnyNarrow(both=3, held=2)},
            f"counts 3 records showing both {BROAD} and any of {N1}, {N2}, more than the 2 showing",
        ),
        ({UNION: AnyNarrow(both=5, held=5)}, "more than the 4 showing one of them"),
    ],
    ids=["unmapped", "above-held", "above-broad"],
)
def test_impossible_any_narrow_counts_are_refused(counts, says):
    with pytest.raises(GapError, match=re.escape(says)):
        Observed(NAME, 10, {N1: 4, N2: 2, BROAD: 4}, several=counts)


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        (((N1, "x"), BROAD), "rows do not map: x"),
        (((N1, BROAD), BROAD), f"join concepts to themselves: {BROAD}"),
    ],
)
def test_an_uncountable_union_is_refused(asked, says):
    with pytest.raises(GapError, match=re.escape(says)):
        observe_records(HAND, HAND_ROWS, name=NAME, several=[asked])


def test_observed_several_is_a_read_only_copy():
    given: dict[Several, AnyNarrow] = {UNION: AnyNarrow(3, 5)}
    observed = Observed(NAME, 10, {N1: 4, N2: 2, BROAD: 4}, several=given)
    given.clear()
    assert observed.several == {UNION: AnyNarrow(3, 5)}
    with pytest.raises(TypeError):
        observed.several[UNION] = AnyNarrow(0, 0)  # ty: ignore[invalid-assignment]


def release(**parents: tuple[str, ...]) -> dict[str, Ontology]:
    """A release of the module's concepts, by the constant's name, each `is_a` its parents."""
    curies = {"A": A, "B": B, "C": C, "D": D, "N1": N1, "N2": N2, "BROAD": BROAD}
    terms = {
        curie: Term(curie, curie, parents.get(name, ()), (), (), False, ())
        for name, curie in curies.items()
    }
    return {"HP": Ontology("hpo", "test", terms)}


SEVERAL: Final = release(N1=(BROAD,), N2=(BROAD,))
SHARE: Final = {N1: 0.4, N2: 0.2, BROAD: 0.4}
P: Final = 1 - (1 - Fraction(0.4)) * (1 - Fraction(0.2))
"""The chance either narrow concept is present, each drawn at its share."""


def _reduced(pseudo: float, ontologies: Mapping[str, Ontology] = SEVERAL) -> ReducedHierarchy:
    order = [row.concept for row in HAND_ROWS]
    return ReducedHierarchy(order, {}, ontologies, rows=HAND_ROWS, pseudo=pseudo)


def _observed(hierarchy: ReducedHierarchy) -> tuple[Observed, Observed]:
    """The hand cell and its label group, counting what `hierarchy` reads."""
    counted = {"pairs": hierarchy.pairs, "several": hierarchy.several}
    cells = record_cells(HAND, HAND_ROWS, name=NAME, axes=UCI_FRAME.cell_axes, **counted)
    group = label_group(HAND, 1, HAND_ROWS, name=NAME, frame=UCI_FRAME, **counted)
    return cells.each[YW1].observed, group


def _several_part(pseudo: float, share: Mapping[str, float] = SHARE) -> SeveralPart:
    hierarchy = _reduced(pseudo)
    part = hierarchy.at(*_observed(hierarchy), share)[BROAD]
    assert isinstance(part, SeveralPart)
    return part


@pytest.mark.parametrize(("pseudo", "given"), [(0.0, 0.6), (20.0, 0.8285714285714286)])
def test_several_narrow_conditional(pseudo, given):
    """At a broad share the cap leaves alone, the part holds the shrunk any-narrow ratio."""
    part = _several_part(pseudo, {**SHARE, BROAD: 0.5})
    assert (part.given, part.both, part.narrow) == ((N1, N2), 9.0, 15.0)
    assert (part.pseudo, part.conditional, part.capped) == (pseudo, given, False)
    complement = float((Fraction(0.5) - P * Fraction(given)) / (1 - P))
    assert (part.any_share, part.complement) == (float(P), complement)


def test_cap_binds_and_keeps_the_marginal():
    part = _several_part(20.0)
    assert part == SeveralPart(
        given=(N1, N2),
        both=9.0,
        narrow=15.0,
        any_share=float(P),
        pseudo=20.0,
        conditional=float(Fraction(0.4) / P),
        complement=0.0,
        capped=True,
    )
    assert abs(part.any_share * part.conditional - 0.4) < 1e-15


def test_no_clamp_leaves_the_conditional_above_the_broad_share():
    """At pseudo-count 0 the conditional is 0.6 over a share of 0.4, and no cap lowers it."""
    part = _several_part(0.0)
    complement = float((Fraction(0.4) - P * Fraction(0.6)) / (1 - P))
    assert (part.conditional, part.complement, part.capped) == (0.6, complement, False)


PAIR_ROWS: Final = (HAND_ROWS[0], HAND_ROWS[2])
ONE: Final = release(N1=(BROAD,))


def _pair(
    cell: tuple[int, int, int],
    group: tuple[int, int, int],
    share: tuple[float, float],
    pseudo: float,
) -> tuple[dict, dict]:
    """`ReducedHierarchy.at` and `Hierarchy.at` of `N1` under `BROAD`.

    `cell` and `group` hold the records showing both, the narrow one and the broad one, of 10 and
    of 40; `share` the narrow and broad shares.
    """
    observed = [
        Observed(name, records, {N1: held, BROAD: broad}, {(N1, BROAD): both})
        for name, records, (both, held, broad) in (("cell", 10, cell), ("group", 40, group))
    ]
    shares = dict(zip((N1, BROAD), share, strict=True))
    order = (N1, BROAD)
    ours = ReducedHierarchy(order, {}, ONE, rows=PAIR_ROWS, pseudo=pseudo)
    assert ours.several == ()
    theirs = Hierarchy(order, {}, ONE, pseudo=pseudo)
    return ours.at(*observed, shares), theirs.at(*observed, shares)


def test_cap_floor_binds():
    ours, theirs = _pair((1, 2, 1), (0, 0, 0), (0.5, 0.9), 0.0)
    assert (theirs[BROAD].conditional, theirs[BROAD].complement, theirs[BROAD].clamped) == (
        0.5,
        1.0,
        True,
    )
    assert ours[BROAD] == SeveralPart(
        given=(N1,),
        both=1.0,
        narrow=2.0,
        any_share=0.5,
        pseudo=0.0,
        conditional=float(1 - (1 - Fraction(0.9)) / Fraction(0.5)),
        complement=1.0,
        capped=True,
    )
    assert ours[BROAD].conditional == pytest.approx(0.8)


@pytest.mark.parametrize(
    "share", [(0.5, 0.6), (1.0, 0.6), (0.0, 0.6)], ids=["open", "always-present", "never-present"]
)
def test_unclamped_one_narrow_part_is_hierarchy_at(share):
    ours, theirs = _pair((3, 5, 6), (12, 20, 24), share, 20.0)
    assert isinstance(ours[BROAD], PairPart)
    assert not ours[BROAD].clamped
    assert ours == theirs


def test_one_narrow_any_is_its_share_exactly():
    ours, _ = _pair((1, 1, 1), (4, 4, 4), (0.1, 0.05), 20.0)
    assert (ours[BROAD].any_share, ours[BROAD].capped) == (0.1, True)
    assert (ours[BROAD].any_share,) != (1 - (1 - 0.1),)


def test_p_zero_draws_the_share():
    part = _several_part(20.0, {N1: 0.0, N2: 0.0, BROAD: 0.4})
    assert (part.any_share, part.complement, part.capped) == (0.0, 0.4, False)
    assert (part.conditional,) == (0.8285714285714286,)


def test_always_present_union_keeps_the_conditional():
    near = 1 - 2**-27
    part = _several_part(20.0, {N1: near, N2: near, BROAD: 0.4})
    assert (part.conditional, part.complement, part.capped) == (0.8285714285714286, None, False)


@pytest.mark.parametrize("shown", [(True, False), (False, True), (True, True), (False, False)])
def test_present_reads_a_union_part_by_any_narrow(shown):
    hierarchy = _reduced(20.0)
    share = {**SHARE, BROAD: 0.5}
    parts = hierarchy.at(*_observed(hierarchy), share)
    part = parts[BROAD]
    assert part.complement is not None
    chance = part.conditional if any(shown) else part.complement
    drawn = [0.0 if one else 0.9 for one in shown]
    base = {concept for concept, one in zip((N1, N2), shown, strict=True) if one}
    below = draw_present(hierarchy, set(), (*drawn, chance - 1e-9), share, parts)
    assert below == {*base, BROAD}
    assert draw_present(hierarchy, set(), (*drawn, chance), share, parts) == base


def test_an_always_present_union_draws_at_the_conditional_either_way():
    hierarchy = _reduced(20.0)
    near = 1 - 2**-27
    share = {N1: near, N2: near, BROAD: 0.4}
    parts = hierarchy.at(*_observed(hierarchy), share)
    assert draw_present(hierarchy, set(), (0.999999999999, 0.999999999999, 0.8), share, parts) == {
        BROAD
    }


CHAIN_ROWS: Final = (row(A, "cp", 1), row(B, "exang", 1), row(C, "fbs", 1))


def test_chain_draws_narrow_first():
    """`C` is_a `B` is_a `A`, so the broadest name sorts first and is still decided last."""
    hierarchy = ReducedHierarchy(
        (A, B, C), {}, release(C=(B,), B=(A,)), rows=CHAIN_ROWS, pseudo=0.0
    )
    assert hierarchy.selection == Selection(((B, A), (C, B)), (), ((C, A),))
    assert (hierarchy.order, hierarchy.decided) == ((A, B, C), (C, B, A))
    holders, both = {A: 5, B: 5, C: 5}, {(B, A): 5, (C, B): 5}
    observed = [Observed(n, k, holders, both) for n, k in (("cell", 10), ("group", 40))]
    share = dict.fromkeys((A, B, C), 0.5)
    parts = hierarchy.at(*observed, share)
    assert {broad: (p.given, p.conditional) for broad, p in parts.items()} == {
        B: (C, 1.0),
        A: (B, 1.0),
    }
    assert hierarchy.present(set(), (0.9, 0.9, 0.1), share, parts) == {A, B, C}
    assert hierarchy.present(set(), (0.1, 0.1, 0.9), share, parts) == set()


def test_a_hierarchy_without_a_kept_pair_draws_nothing():
    rows = (row(A, "cp", 1), row(B, "cp", 2))
    found = ReducedHierarchy((A, B), {}, release(A=(B,)), rows=rows, pseudo=20.0)
    assert found.selection == Selection((), ((A, B),), ())
    assert (found.pairs, found.several, found.draws) == ((), (), False)
    observed = Observed("cell", 1, {A: 1, B: 0})
    assert found.at(observed, observed, {A: 1.0, B: 0.0}) == {}
    assert _reduced(20.0).draws
    assert Hierarchy((N1, BROAD), {}, ONE, pseudo=20.0).draws


REDUCED: Final = DrawSpec(hierarchy=20.0, reduced=True)


def test_hierarchy_for_builds_what_the_spec_reads():
    order = (N1, N2, BROAD)
    assert hierarchy_for(order, {}, SEVERAL, rows=HAND_ROWS, spec=DEFAULT_SPEC) is None
    found = hierarchy_for(order, {}, SEVERAL, rows=HAND_ROWS, spec=REDUCED)
    assert isinstance(found, ReducedHierarchy)
    assert (found.pseudo, found.several) == (20.0, (UNION,))
    assert found.selection.kept == found.pairs == ((N1, BROAD), (N2, BROAD))
    none = hierarchy_for(order, {}, release(), rows=HAND_ROWS, spec=REDUCED)
    assert isinstance(none, ReducedHierarchy)
    assert not none.draws
    for spec in (DrawSpec(hierarchy=0.0), DrawSpec(closed=True)):
        plain = hierarchy_for((N1, BROAD), {}, ONE, rows=PAIR_ROWS, spec=spec)
        assert isinstance(plain, Hierarchy)
        assert plain.pseudo == spec.hierarchy


def test_hierarchy_for_reads_a_nested_pair_of_drawn_concepts():
    """The inner concept is `is_a` the outer one too, so it leaves its narrow ones."""
    found = hierarchy_for((N1, N2, BROAD), {BROAD: N1}, SEVERAL, rows=HAND_ROWS, spec=REDUCED)
    assert isinstance(found, ReducedHierarchy)
    assert (found.pairs, found.several) == (((N1, BROAD), (N2, BROAD)), ())
    assert (found.graph.narrow, found.graph.inner) == ({BROAD: (N2,)}, {BROAD: N1})
    alone = hierarchy_for((N1, BROAD), {BROAD: N1}, release(), rows=PAIR_ROWS, spec=REDUCED)
    assert isinstance(alone, ReducedHierarchy)
    assert (alone.pairs, alone.draws, alone.decided) == ((), True, (N1, BROAD))
    undrawn = hierarchy_for((N2,), {BROAD: N1}, release(), rows=HAND_ROWS, spec=REDUCED)
    assert isinstance(undrawn, ReducedHierarchy)
    assert not undrawn.draws


def test_hierarchy_for_refuses_an_outer_below_its_inner():
    """`N1` is `is_a` `BROAD`, so an `N1` holding `BROAD` would be decided both before and after."""
    with pytest.raises(ValueError, match="hold a cycle"):
        hierarchy_for((N1, BROAD), {N1: BROAD}, ONE, rows=PAIR_ROWS, spec=REDUCED)


DIAMOND_ROWS: Final = tuple(
    row(concept, field, 1) for concept, field in ((A, "cp"), (B, "exang"), (C, "fbs"), (D, "slope"))
)


def test_hierarchy_for_reads_a_shared_descendant():
    releases = release(A=(B, C), B=(D,), C=(D,))
    found = hierarchy_for((A, B, C, D), {}, releases, rows=DIAMOND_ROWS, spec=REDUCED)
    assert isinstance(found, ReducedHierarchy)
    assert (found.several, found.shared) == ((((B, C), D),), (D,))


def test_two_broad_concepts_over_one_narrow_one_share_nothing_below():
    """`A` under both `B` and `C`: each holds one narrow concept, so neither union is dependent."""
    found = hierarchy_for((A, B, C), {}, release(A=(B, C)), rows=DIAMOND_ROWS[:3], spec=REDUCED)
    assert found is not None
    assert found.pairs == ((A, B), (A, C))


def test_independent_narrow_concepts_with_narrow_ones_of_their_own_are_drawn():
    found = hierarchy_for(
        (A, B, C, D), {}, release(A=(B,), B=(D,), C=(D,)), rows=DIAMOND_ROWS, spec=REDUCED
    )
    assert isinstance(found, ReducedHierarchy)
    assert (found.several, found.shared) == ((((B, C), D),), ())
    assert found.decided == (A, C, B, D)
