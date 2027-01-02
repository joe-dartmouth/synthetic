"""`bko-draw`'s plan of every dataset, read from its mapping rows and the pinned releases.

The plan tests build a frame and call `plan_hierarchy`; no test fits or scores, and one draws.
Others read which arms `_check_draw` refuses on SUPPORT2, PhysioNet 2012, NHAMCS and ACS, and what
E24's and E25's runs need before they start: that each of their direct arms plans on its frame, that
`bko-draw-logic` draws the Synthea holdout E13 stopped on, and that `e24-uci`'s registered values
are the split's. The file is skipped unless `--releases` is passed, since the gate reads no `data/`;
an absent snapshot or release fails it rather than skipping it.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from math import prod
from typing import BinaryIO, Final, NamedTuple

import pytest

from bko.datasets.cells import LABEL, counts_by_cell
from bko.datasets.fetch import default_data_dir
from bko.datasets.frames import FrameSpec
from bko.datasets.sources import UCI_HEART_DISEASE
from bko.datasets.split import uci_split
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, field_rows, held_split, load
from bko.evaluate.data_reach import RecordBuiltFrameError, dataset_releases, frame
from bko.evaluate.direct import WRAPPERS, _check_draw, direct_arm
from bko.evaluate.direct_arms import DIRECT_ARMS, DRAW_ARM, DRAW_LOGIC_ARM, DRAW_NOHIER_ARM
from bko.evaluate.experiment import gap_request
from bko.evaluate.guided import Knowledge
from bko.evaluate.named_runs import RUNS
from bko.evaluate.perturb import unmapped
from bko.evaluate.prepare import prepared
from bko.evaluate.runs_draw import E24, E25
from bko.gaps.observe import AnyNarrow, Observed
from bko.gaps.scope import load_scope
from bko.generate.absent_sets import absent, count_sets
from bko.generate.direct import plan_exclusive, plan_hierarchy
from bko.generate.reduced_hierarchy import ReducedHierarchy, SeveralPart
from bko.ontology.terms import Ontology


pytestmark = [pytest.mark.releases, pytest.mark.integration]


def _no_fetch(url: str, timeout: float) -> BinaryIO:
    msg = f"a release test fetched {url} ({timeout} s)"
    raise AssertionError(msg)


CONTEXT: Final = Context(open_url=_no_fetch)


@functools.cache
def _frame(dataset: Dataset) -> FrameSpec:
    """`dataset`'s frame, its records loaded only where the frame is built from them."""
    try:
        return frame(dataset)
    except RecordBuiltFrameError:
        return load(dataset, default_data_dir(), CONTEXT).frame


@functools.cache
def _ontologies(dataset: Dataset) -> Mapping[str, Ontology]:
    concepts = {row.concept for row in field_rows(dataset, CONTEXT)}
    releases = dataset_releases(dataset, CONTEXT)
    return load_scope(concepts, default_data_dir(), releases=releases, open_url=_no_fetch)[0]


@functools.cache
def _planned(dataset: Dataset) -> ReducedHierarchy:
    rows, spec = field_rows(dataset, CONTEXT), DIRECT_ARMS[DRAW_ARM]
    hierarchy = plan_hierarchy(rows, _ontologies(dataset), _frame(dataset), spec)
    assert isinstance(hierarchy, ReducedHierarchy)
    return hierarchy


class Plan(NamedTuple):
    """The counts of a dataset's `pairs` log line that no record decides."""

    kept: int = 0
    dropped: int = 0
    implied: int = 0
    several: int = 0
    nested: int = 0
    shared: int = 0


NO_PAIR: Final = Plan()

PLANS: Final[Mapping[Dataset, Plan]] = {
    Dataset.SUPPORT2: Plan(kept=2, several=1),
    Dataset.PHYSIONET2012: NO_PAIR,
    Dataset.NHAMCS: Plan(kept=26, implied=3, several=5),
    Dataset.ACS: Plan(dropped=247),
    Dataset.NHANES: NO_PAIR,
    Dataset.DIABETES_CODES_AUTO_LOCAL: Plan(kept=6, implied=1, several=1),
    Dataset.DIABETES_GROUPS: Plan(kept=8, implied=1, several=2),
    Dataset.DIABETES: Plan(kept=2),
    Dataset.DIABETES_SUPPORTED: Plan(kept=2),
    Dataset.DIABETES_CODES: Plan(kept=1),
    Dataset.SYNTHEA: Plan(kept=1),
    Dataset.UCI: Plan(kept=1, nested=1),
    Dataset.NVD: Plan(kept=1100, implied=1828, several=188, shared=12),
    Dataset.VCDB: Plan(kept=48, several=5),
    Dataset.CRC_MA: NO_PAIR,
    Dataset.CRC_TX: NO_PAIR,
    Dataset.CRC_NATIONAL: NO_PAIR,
    Dataset.TABLESHIFT_ID: NO_PAIR,
    Dataset.TABLESHIFT_OOD: NO_PAIR,
}
"""Each dataset's plan with every count fixed; E22's other variants, which no draw arm runs on,
are read by `test_every_dataset_plans` alone."""

EXCLUSIVE: Final[Mapping[Dataset, Mapping[str, int]]] = {
    **{dataset: {} for dataset in Dataset},
    Dataset.SUPPORT2: {"dzgroup": 6, "temp": 2, "wblc": 2},
    Dataset.ACS: {"OCCP": 511},
}
"""Each dataset's fields drawn as one category, with how many concepts each holds. No dataset a
development run reads holds one, so `bko-draw` keeps its bytes there."""

OVERLAP: Final[Mapping[Dataset, tuple[str, ...]]] = {
    **dict.fromkeys(Dataset, ()),
    Dataset.UCI: ("restecg",),
}
"""Each dataset's fields two concepts read alone by codes they share, which hold no category."""

SEVERAL: Final[Mapping[Dataset, tuple[str, ...]]] = {
    Dataset.SUPPORT2: ("MONDO:0004992",),
    Dataset.NHAMCS: (
        "MONDO:0004777",
        "MONDO:0004785",
        "MONDO:0004992",
        "MONDO:0005015",
        "MONDO:0011057",
    ),
    Dataset.DIABETES_CODES_AUTO_LOCAL: ("MONDO:0005249",),
    Dataset.DIABETES_GROUPS: ("MONDO:0004995", "MONDO:0005002"),
}
"""The broad concepts over several narrow ones, on each health frame that holds one."""

NVD_SHARED: Final = tuple(
    f"CWE:{n}" for n in (74, 119, 162, 284, 662, 664, 668, 691, 693, 707, 710, 1390)
)
"""`nvd`'s broad concepts two of whose narrow ones share a descendant."""


def _plan(hierarchy: ReducedHierarchy) -> Plan:
    return Plan(
        *map(len, hierarchy.selection),
        len(hierarchy.several),
        len(hierarchy.graph.inner),
        len(hierarchy.shared),
    )


@pytest.mark.parametrize("dataset", list(Dataset))
def test_every_dataset_plans(dataset: Dataset):
    """`bko-draw` refuses no dataset, and only `nvd` shares a descendant and only `uci` nests."""
    hierarchy = _planned(dataset)
    assert bool(hierarchy.shared) == (dataset is Dataset.NVD)
    assert bool(hierarchy.graph.inner) == (dataset is Dataset.UCI)
    assert hierarchy.draws == bool(hierarchy.pairs or hierarchy.graph.inner)


@pytest.mark.parametrize("dataset", list(PLANS))
def test_each_plan_holds_its_counts(dataset: Dataset):
    expected = PLANS[dataset]
    hierarchy = _planned(dataset)
    assert _plan(hierarchy) == expected
    assert hierarchy.draws == (expected.kept > 0)


@pytest.mark.parametrize("dataset", list(Dataset))
def test_the_fields_drawn_as_one_category(dataset: Dataset):
    """On both paths alike, and no group is left for a kept pair's broad concept."""
    rows, releases = field_rows(dataset, CONTEXT), _ontologies(dataset)
    found = _planned(dataset).exclusive
    assert {group.field: len(group.concepts) for group in found.drawn} == EXCLUSIVE[dataset]
    assert found.left == ()
    assert found.overlap == OVERLAP[dataset]
    nohier = DIRECT_ARMS[DRAW_NOHIER_ARM]
    assert plan_exclusive(rows, releases, _frame(dataset), nohier) == found


@pytest.mark.parametrize("dataset", list(SEVERAL))
def test_the_broad_concepts_over_several_narrow_ones(dataset: Dataset):
    assert tuple(broad for _, broad in _planned(dataset).several) == SEVERAL[dataset]


def test_support2s_broad_concept_is_over_two():
    ((narrow, _),) = _planned(Dataset.SUPPORT2).several
    assert len(narrow) == 2


@pytest.mark.parametrize("dataset", list(Dataset))
def test_no_broad_concepts_narrow_ones_fill_a_category(dataset: Dataset):
    """So no category's shares put `P` at 1, where a broad concept is drawn at its conditional."""
    hierarchy = _planned(dataset)
    for group in hierarchy.exclusive.drawn:
        for narrow in hierarchy.graph.narrow.values():
            assert not frozenset(group.concepts) <= frozenset(narrow)


def test_ucis_nested_pair():
    assert dict(_planned(Dataset.UCI).graph.inner) == {"HP:0003115": "HP:0001712"}


def test_nvds_shared_concepts_and_sets():
    """The sets are the distinct groups `absent` memoizes, over every broad concept's narrow set.

    Each group of two or more concepts counts, and each one-concept group too, as
    `bko.generate.absent_sets.count_sets` counts them.
    """
    hierarchy = _planned(Dataset.NVD)
    assert sorted(hierarchy.shared) == sorted(NVD_SHARED)
    assert count_sets(hierarchy.graph) == 1038


def _planted(hierarchy: ReducedHierarchy) -> tuple[Observed, Observed, dict[str, float]]:
    """A cell and a label group of 8 records showing half of each pair, and one share each.

    The shares are distinct odd multiples of 1/1024 below 1/2, so each is a float exactly.
    """
    order = hierarchy.order
    share = {concept: (2 * place + 1) / 1024 for place, concept in enumerate(order)}
    assert len(order) <= 256
    both = dict.fromkeys(hierarchy.pairs, 4)
    several = dict.fromkeys(hierarchy.several, AnyNarrow(4, 8))
    cell, group = (
        Observed(name, 8, dict.fromkeys(order, 8), both, several) for name in ("cell", "group")
    )
    return cell, group, share


def _product(share: Mapping[str, float], narrow: Iterable[str]) -> Fraction:
    return 1 - prod((1 - Fraction(share[one]) for one in narrow), start=Fraction(1))


def _sum(share: Mapping[str, float], narrow: Iterable[str]) -> Fraction:
    return sum((Fraction(share[one]) for one in narrow), Fraction(0))


@pytest.mark.parametrize(
    ("dataset", "chance"), [(Dataset.SUPPORT2, _sum), (Dataset.NHAMCS, _product)]
)
def test_p_is_the_sum_on_support2_and_the_product_on_nhamcs(
    dataset: Dataset, chance: Callable[[Mapping[str, float], Iterable[str]], Fraction]
):
    """At planted shares, no record's, each union's `P` is exact.

    SUPPORT2's two narrow concepts are codes of `dzgroup`, one category; NHAMCS's are independent.
    """
    hierarchy = _planned(dataset)
    cell, group, share = _planted(hierarchy)
    parts = hierarchy.at(cell, group, share)
    assert hierarchy.several
    for narrow, broad in hierarchy.several:
        part, expected = parts[broad], chance(share, narrow)
        assert isinstance(part, SeveralPart)
        assert part.given == narrow
        assert not part.shared
        assert 1 - absent(frozenset(narrow), hierarchy.graph, parts, share, {}) == expected
        assert Fraction(part.any_share) == Fraction(float(expected))


def _knowledge(dataset: Dataset) -> Knowledge:
    return Knowledge(dataset, _ontologies(dataset), (), field_rows(dataset, CONTEXT))


@pytest.mark.parametrize(
    "name", [*(f"e24-{name}" for name in E24), *(f"e25-{name}" for name in E25)]
)
def test_every_direct_arm_of_every_draw_run_plans(name: str):
    """`run_direct`'s refusals, read before a queue starts. A plan draws no record."""
    run = RUNS[name]
    knowledge, spec = _knowledge(run.dataset), _frame(run.dataset)
    direct = [arm for arm in run.experiment.arms if arm in DIRECT_ARMS]
    assert DRAW_ARM in direct
    for arm in direct:
        _check_draw(DIRECT_ARMS[arm], knowledge, spec)
    free = unmapped(knowledge.field_rows, frame=spec)
    assert bool(free) == (run.dataset not in NO_FREE_FIELD)


def test_draw_logic_draws_the_synthea_holdout_e13_stopped_on(caplog: pytest.LogCaptureFixture):
    """`e25-synthea`'s gap fill at holdout 8, whose closure forces a pattern no donor shows.

    E13's `bko-logic` stopped there. The fill widens to records of either label, with no fit and no
    score.
    """
    caplog.set_level(logging.INFO, logger="bko.generate")
    experiment, holdout = RUNS["e25-synthea"].experiment, 8
    data = load(Dataset.SYNTHEA, default_data_dir(), CONTEXT)
    train = prepared(held_split(data, holdout), experiment, axes=data.frame.cell_axes).ablated.train
    request = gap_request(
        train,
        experiment,
        seed=holdout,
        frame=data.frame,
        rows=data.field_rows,
        source_name=data.name,
    )
    inner = direct_arm(DRAW_LOGIC_ARM, _knowledge(Dataset.SYNTHEA), experiment, None)
    arm = WRAPPERS[DRAW_LOGIC_ARM](inner, unmapped(data.field_rows, frame=data.frame))
    added = arm(train, request).added
    assert len(added) == sum(request.quota.values()) > 0
    assert any(m.startswith("widen ") and " step=either " in m for m in caplog.messages)


NO_FREE_FIELD: Final = (Dataset.SYNTHEA, Dataset.DIABETES_SUPPORTED)
"""The runs' frames on which an arm of `COHERENT_ARMS` has no field to redraw."""

HIER_ARMS: Final = ("bko-hier-0", "bko-hier-w", "bko-hier-closed", "bko-direct-2")
KB_ARMS: Final = ("bko-kb", "bko-draw-kb")
LOGIC_ARMS: Final = ("bko-logic", "bko-draw-logic")

NO_PAIR_SAYS: Final = (
    "a conditional draw needs an is_a pair among the drawn concepts, and none joins"
)

ACS_SEVERAL: Final = (
    *(11900000, 13200000, 15124000, 15200000, 17200000, 19100000, 19300000, 19303000),
    *(19400000, 21109000, 27102000, 27400000, 29100000, 29112000, 29203000, 29205000),
    *(31909000, 33300000, 33909000, 37301000, 39300000, 39509000, 43300000, 43400000),
    *(43900000, 47200000, 47400000, 47500000, 49209000, 49900000, 49904000, 51200000),
    *(51400000, 51403000, 51700000, 51900000, 53400000, 53600000, 53700000),
)
"""The OccO numbers of ACS's broad concepts over several narrow ones, before any reduction."""


def _several_says(*concepts: str) -> str:
    return f"{', '.join(concepts)} each hold more than one narrow concept; one is drawn given"


def _free_says(frame_name: str, field: str) -> str:
    return f"frame {frame_name}: {field} is a free field, which K gives no value"


REFUSED: Final[Mapping[Dataset, Mapping[str, str]]] = {
    Dataset.SUPPORT2: {
        **dict.fromkeys(HIER_ARMS, _several_says("MONDO:0004992")),
        **dict.fromkeys(KB_ARMS, _free_says("support2", "num.co")),
    },
    Dataset.PHYSIONET2012: {
        **dict.fromkeys(HIER_ARMS, NO_PAIR_SAYS),
        **dict.fromkeys(KB_ARMS, _free_says("physionet2012", "ICUType")),
        "bko-tree": (
            "the field rows of dataset physionet2012 hold no tree field of frame physionet2012"
        ),
    },
    Dataset.NHAMCS: {
        **dict.fromkeys(
            HIER_ARMS,
            _several_says(
                *("MONDO:0002356", "MONDO:0004777", "MONDO:0004785"),
                *("MONDO:0004992", "MONDO:0005015", "MONDO:0011057"),
            ),
        ),
        **dict.fromkeys(KB_ARMS, _free_says("nhamcs", "ETOHAB")),
    },
    Dataset.ACS: {
        **dict.fromkeys(HIER_ARMS, _several_says(*(f"OCCO:{n}" for n in ACS_SEVERAL))),
        **dict.fromkeys(KB_ARMS, _free_says("acs", "COW")),
        **dict.fromkeys(
            LOGIC_ARMS,
            "a component of 13 concepts, OCCO:11900000 first, is above 12; "
            "its assignments are not enumerated",
        ),
    },
}
"""Each of the four frames' direct arms that `_check_draw` refuses, with its message; every other
arm of `DIRECT_ARMS` plans there."""


@pytest.mark.parametrize("dataset", list(REFUSED))
def test_the_arms_each_frame_refuses(dataset: Dataset):
    """Plans only: no draw, fit or score on any of the four frames."""
    knowledge, spec = _knowledge(dataset), _frame(dataset)
    found = {}
    for arm, draw in DIRECT_ARMS.items():
        try:
            _check_draw(draw, knowledge, spec)
        except ValueError as exc:
            found[arm] = str(exc)
    assert found == REFUSED[dataset]


def test_e24_uci_literals():
    """`e24-uci`'s fill target is its cell's training count and its cutoff the prevalence."""
    experiment = RUNS["e24-uci"].experiment
    train = uci_split(
        default_data_dir(), source=UCI_HEART_DISEASE, open_url=_no_fetch, seed=0
    ).train
    assert experiment.removal is not None
    held = counts_by_cell(train, axes=_frame(Dataset.UCI).cell_axes)
    assert held[experiment.removal.cell] == experiment.fill_to == 32
    assert (int(train[LABEL].sum()), len(train)) == (110, 238)
    assert str(experiment.cutoff) == f"{110 / 238:.4f}" == "0.4622"
