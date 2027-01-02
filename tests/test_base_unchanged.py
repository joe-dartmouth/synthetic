"""The `RUNS` entries, arm specs and `diabetes` frame of `origin/main` before the draw units hold.

A recorded run folder is re-read under its `RUNS` entry, its arms' specs and its dataset's frame and
rows, so a unit that adds runs, arms or a frame may change none of them (`tasks/direct-index.md`,
What every unit relies on). `ADDED` holds the run keys each later unit adds, in landing order, and
`ADDED_DIGESTS` one digest per unit; a unit that adds runs appends its keys and their digest, and
edits no earlier value but for the one family changed in place, `bko-draw` and its ablations:
`ADDED_DIGESTS`' E25 value and `DRAW_ARMS_DIGEST` hold the donor floor and `bko-draw-nofloor`, and
`UNFLOORED_E25_DIGEST` and `UNFLOORED_ARMS_DIGEST` hold the same code read with the floor at 1 and
that arm left out, the digests their units landed. `DRAW_ARMS` and `DRAW_FIELDS` hold the arms and
spec fields at the later base commit that has `bko-draw`. `EXCLUSIVE_ARMS` holds the arms that set
`exclusive`, the one spec field added since, which no digest here reads.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterable, Mapping
from itertools import combinations
from types import FunctionType
from typing import Final

from bko.evaluate.direct import WRAPPERS
from bko.evaluate.direct_arms import (
    COHERENT_ARMS,
    DIRECT_ARMS,
    DRAW_FLOOR,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
)
from bko.evaluate.named_runs import RUNS
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME, DIABETES_INDICATORS
from bko.ontology.icd9 import LAB_MAPPINGS
from tests._named_run_keys import LETTERS


ADDED: Final[tuple[frozenset[str], ...]] = (
    frozenset(
        f"e24-{run}{letter}"
        for run in ("groups-thin", "groups-empty", "auto-thin", "auto-empty", "uci")
        for letter in ("", *LETTERS)
    ),
    frozenset(
        f"e25-{run}{letter}"
        for run in (
            *("groups-thin", "groups-empty", "thin", "empty"),
            *("synthea", "supported-thin", "supported-empty"),
        )
        for letter in ("", *LETTERS)
    ),
)
"""The `RUNS` keys each unit after the base commit adds, in landing order."""

ADDED_DIGESTS: Final[tuple[str, ...]] = (
    "53c5afc94db3103c22bf083355a828c50cf4cee812e488d2df422dbc79e5b1e0",
    "82d2047d3c971165ed8e97ed3a5db47288e255f57383b1862e6a49203c654e90",
)
"""`_runs_digest` of each `ADDED` layer, taken when its unit lands; E25's holds `bko-draw-nofloor`
in its four thinned runs, `e25-groups-thin`, `e25-thin`, `e25-synthea` and `e25-supported-thin`,
and their slices."""

UNFLOORED_E25_DIGEST: Final = "ce318575e734c6872eb3d149ee538a5c020420be4b35d1d47c3d38eba6e9fde5"
"""`_runs_digest` of `ADDED`'s E25 layer with `bko-draw-nofloor` left out of every run's arms: the
layer's digest at `f319050fe`, where E25 landed."""

LATER: Final[frozenset[str]] = frozenset[str]().union(*ADDED)
"""Every key of `RUNS` the base commit lacks."""

BASE_DIGEST: Final = "2983c1f7a40406a28c0a3f29b9c710de20a5ef59cef82759d09aa1cd70d3743f"
"""`_runs_digest` of every key of `RUNS` at the base commit, `90bb1d599`."""

BASE_ARMS: Final = (
    *("bko-direct", "bko-logic", "bko-direct-pram", "bko-nomap", "bko-capped", "bko-micro"),
    *("bko-tree", "bko-hier-0", "bko-hier-w", "bko-hier-closed", "bko-coherent", "bko-direct-2"),
    *("bko-donor", "bko-pool-random", "bko-pool-all", "bko-kb"),
)
"""Every key of `DIRECT_ARMS` at the base commit, in its order."""

BASE_FIELDS: Final = (
    *("presence", "mapped", "min_donors", "reuse_cap", "tree", "hierarchy", "closed", "pool"),
    *("donors", "microaggregate"),
)
"""Every field of `DrawSpec` at the base commit, in its order."""

ARMS_DIGEST: Final = "4bfab51a2a7efc97d67c7684977e453c32545fd78a0cee20d9ab977c77773e88"
"""The sha256 of each `BASE_ARMS` arm's name, its spec's value of each of `BASE_FIELDS`, whether it
is coherent and its wrapper's qualified name, at the base commit. A field a later unit adds is not
read, and a changed default is."""

DRAW_ARMS: Final = (*BASE_ARMS, "bko-draw")
"""Every key of `DIRECT_ARMS` at `6912d4a00`, the base commit of the core ablations."""

DRAW_FIELDS: Final = (*BASE_FIELDS, "reduced")
"""Every field of `DrawSpec` at `6912d4a00`, in its order."""

EXCLUSIVE_ARMS: Final = (
    *("bko-draw", "bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nofloor"),
)
"""The arms whose spec sets `exclusive`. A frame on which no field's concepts exclude each other
gives them the bytes they have without it, and no run of `LATER` or of the base commit reads
another frame with one of them (`tests/test_generate_draw_pinned.py`)."""

DRAW_ARMS_DIGEST: Final = "6ca72ca69674145a9739af6b39e39afade198c055e29f715ef22446b65aed9b4"
"""`_arms_digest` of `DRAW_ARMS` over `DRAW_FIELDS`: the code at `6912d4a00` but for `bko-draw`'s
`min_donors`, which is its donor floor, `bko.evaluate.direct_arms.DRAW_FLOOR`, and `exclusive`,
which `DRAW_FIELDS` leaves out."""

UNFLOORED_ARMS_DIGEST: Final = "3da42717ba6c08f6962eabf4a4280edb7925b2a55982e6ae3d603382acc5676a"
"""`_arms_digest` of `DRAW_ARMS` over `DRAW_FIELDS` with each floor of `DRAW_FLOOR` read as 1: the
digest of the code at `6912d4a00`."""

DIABETES_DIGEST: Final = "224b48cbddc1e3771ec1d0392515dcc7ac5e75cafed980b5ade05d74db27cf9c"
"""The sha256 of `_plain` of the `diabetes` frame, its indicators, its field rows and its lab rows
at the base commit."""


def _runs_digest(keys: Iterable[str], *, without: str | None = None) -> str:
    """The sha256 of `<key>\\t<repr(NamedRun)>\\n` over `keys`, read from `RUNS`.

    `without` names an arm left out of each run's arms before its `repr` is taken.
    """
    lines = ""
    for key in keys:
        run = RUNS[key]
        arms = tuple(arm for arm in run.experiment.arms if arm != without)
        run = dataclasses.replace(run, experiment=dataclasses.replace(run.experiment, arms=arms))
        lines += f"{key}\t{run!r}\n"
    return hashlib.sha256(lines.encode()).hexdigest()


def _wrapper(name: str) -> str | None:
    """The qualified name of what wraps the arm `name`; None for an arm nothing wraps.

    The name alone: a change inside a wrapper's body is not read here.
    """
    wrapper = WRAPPERS.get(name)
    if wrapper is None:
        return None
    assert isinstance(wrapper, FunctionType)
    return f"{wrapper.__module__}.{wrapper.__qualname__}"


def _arms_digest(names: Iterable[str], fields: Iterable[str], *, unfloored: bool = False) -> str:
    """The sha256 of each arm's name, spec at `fields`, coherence and wrapper, one line per arm.

    `unfloored` reads a `min_donors` of `DRAW_FLOOR` as 1.
    """
    read = tuple(fields)
    lines = ""
    for name in names:
        values = DIRECT_ARMS[name].values()
        if unfloored and values["min_donors"] == DRAW_FLOOR:
            values["min_donors"] = 1
        spec = tuple((field, values[field]) for field in read)
        lines += f"{(name, spec, name in COHERENT_ARMS, _wrapper(name))!r}\n"
    return hashlib.sha256(lines.encode()).hexdigest()


def _plain(value: object) -> object:
    """`value` with each dataclass and mapping as its items in order and each set sorted."""
    if dataclasses.is_dataclass(value):
        names = (field.name for field in dataclasses.fields(value))
        return tuple((name, _plain(getattr(value, name))) for name in names)
    if isinstance(value, Mapping):
        return tuple((key, _plain(held)) for key, held in value.items())
    if isinstance(value, frozenset):
        return tuple(sorted(value))
    if isinstance(value, tuple):
        return tuple(_plain(held) for held in value)
    return value


def test_base_runs_unchanged() -> None:
    assert RUNS.keys() >= LATER
    assert _runs_digest(key for key in RUNS if key not in LATER) == BASE_DIGEST


def test_each_layer_of_added_runs_is_unchanged() -> None:
    assert all(first.isdisjoint(second) for first, second in combinations(ADDED, 2))
    assert tuple(_runs_digest(k for k in RUNS if k in layer) for layer in ADDED) == ADDED_DIGESTS


def test_base_arm_specs_unchanged() -> None:
    assert _arms_digest(BASE_ARMS, BASE_FIELDS) == ARMS_DIGEST


def test_the_draw_arm_and_every_spec_field_beside_it_are_unchanged() -> None:
    assert _arms_digest(DRAW_ARMS, DRAW_FIELDS) == DRAW_ARMS_DIGEST


def test_the_floor_and_nofloor_are_all_that_moved_the_draw_units_digests() -> None:
    """With the floor read as 1 and `bko-draw-nofloor` left out, each unit's landed digest holds."""
    assert _arms_digest(DRAW_ARMS, DRAW_FIELDS, unfloored=True) == UNFLOORED_ARMS_DIGEST
    e25 = [key for key in RUNS if key in ADDED[1]]
    assert _runs_digest(e25, without=DRAW_NOFLOOR_ARM) == UNFLOORED_E25_DIGEST
    assert _runs_digest(e25) != UNFLOORED_E25_DIGEST
    assert DRAW_NOFLOOR_ARM not in DRAW_ARMS
    floored = [name for name in DRAW_ARMS if DIRECT_ARMS[name].min_donors == DRAW_FLOOR]
    assert floored == ["bko-draw"], "no arm of the base commit sits at the floor"


def test_exclusive_is_the_one_field_added_and_its_arms_alone_set_it() -> None:
    fields = tuple(DIRECT_ARMS["bko-direct"].values())
    assert fields == (*DRAW_FIELDS, "exclusive")
    assert tuple(name for name, spec in DIRECT_ARMS.items() if spec.exclusive) == EXCLUSIVE_ARMS
    assert DRAW_NOEXCLUSIVE_ARM not in {arm for run in RUNS.values() for arm in run.experiment.arms}


def test_the_diabetes_frame_and_rows_are_unchanged() -> None:
    held = (DIABETES_FRAME, DIABETES_INDICATORS, DIABETES_FIELD_ROWS, LAB_MAPPINGS)
    assert hashlib.sha256(repr(_plain(held)).encode()).hexdigest() == DIABETES_DIGEST
