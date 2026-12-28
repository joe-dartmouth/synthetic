"""E24's runs: `bko-draw`, the reduced-pairs arm, on three development frames.

`E24` holds each run's experiment, settings and dataset, and `DRAW_RUNS` the named runs with their
ten holdout slices. Each is E23's run with `bko-draw` the candidate in `bko-direct-2`'s place: two
on `diabetes-groups` and two on `diabetes-codes-auto-local` at E6's removals, and one on UCI Heart
Disease at its own. `bko.evaluate.named_runs.RUNS` names them (`docs/EVIDENCE.md`, E24).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from bko.evaluate.data import Dataset
from bko.evaluate.direct_arms import COHERENT_ARM, DIRECT_ARM, DRAW_ARM
from bko.evaluate.experiment import REAL_ARM, Experiment, Removal
from bko.evaluate.named_run import NamedRun, holdout_slices
from bko.evaluate.runs_diabetes import E6_SETTINGS, E6_SLICES
from bko.evaluate.runs_direct import E23_EMPTY, E23_THIN
from bko.generate.messages import SETTINGS, Settings


E24_ARMS: Final[tuple[str, ...]] = ("none", REAL_ARM, DIRECT_ARM, DRAW_ARM)
"""The arms of E24's automatic-codes and UCI runs."""

E24_GROUPS_ARMS: Final[tuple[str, ...]] = ("none", REAL_ARM, DIRECT_ARM, COHERENT_ARM, DRAW_ARM)
"""The arms of E24's `diabetes-groups` runs: `bko-coherent` too, which is `bko-draw` without its
hierarchy draw, for the candidate rule's second condition (`docs/EVIDENCE.md`, E24)."""

UCI_CELL: Final = ("<55", "male", 1)
"""`e24-uci`'s removed cell: men under 55 with heart disease."""


def _drawn(base: Experiment, arms: tuple[str, ...]) -> Experiment:
    """`base`, an E23 run, with `arms` and `bko-draw` its candidate."""
    return replace(base, arms=arms, candidate=DRAW_ARM)


E24: Final[Mapping[str, tuple[Experiment, Settings, Dataset]]] = MappingProxyType(
    {
        "groups-thin": (_drawn(E23_THIN, E24_GROUPS_ARMS), E6_SETTINGS, Dataset.DIABETES_GROUPS),
        "groups-empty": (_drawn(E23_EMPTY, E24_GROUPS_ARMS), E6_SETTINGS, Dataset.DIABETES_GROUPS),
        "auto-thin": (
            _drawn(E23_THIN, E24_ARMS),
            E6_SETTINGS,
            Dataset.DIABETES_CODES_AUTO_LOCAL,
        ),
        "auto-empty": (
            _drawn(E23_EMPTY, E24_ARMS),
            E6_SETTINGS,
            Dataset.DIABETES_CODES_AUTO_LOCAL,
        ),
        "uci": (
            replace(
                _drawn(E23_EMPTY, E24_ARMS),
                removal=Removal(UCI_CELL, 1.0),
                fill_to=32,
                cutoff=0.4622,
            ),
            SETTINGS,
            Dataset.UCI,
        ),
    }
)
"""E24's runs, by the word each is named with: `E23_THIN` and `E23_EMPTY` with `bko-draw` the
candidate against `bko-direct` and `none`. `uci` removes all of `UCI_CELL` and calls a record
positive at the training prevalence, 110 of 238. Its `fill_to` is the cell's 32 training rows, and
is inert: under `E23_EMPTY`'s `expected-size` rule each flagged cell is asked the rule's count
(`bko.evaluate.requests.gap_request`). Both figures are read from the seed-0 split. No arm calls the
API, so the ceiling is inert."""


DRAW_RUNS: Final[Mapping[str, NamedRun]] = MappingProxyType(
    {
        key: run
        for name, (experiment, settings, dataset) in E24.items()
        for key, run in {
            f"e24-{name}": NamedRun(experiment, settings, dataset),
            **holdout_slices(experiment, E6_SLICES, settings, dataset, f"e24-{name}"),
        }.items()
    }
)
"""E24's named runs: each `e24-<name>` of `E24`, then its `E6_SLICES` holdout slices."""
