"""E24's and E25's runs: `bko-draw`, the reduced-pairs arm, and its core ablations.

`E24` and `E25` hold each run's experiment, settings and dataset, and `DRAW_RUNS` the named runs
with their ten holdout slices. Each is E23's run with `bko-draw` the candidate in `bko-direct-2`'s
place. E24 holds two runs on `diabetes-groups` and two on `diabetes-codes-auto-local` at E6's
removals, and one on UCI Heart Disease at its own. E25 adds the core ablations to `bko-draw` on
`diabetes-groups`, on E23's three runs and on `diabetes-supported`.
`bko.evaluate.named_runs.RUNS` names them (`docs/EVIDENCE.md`, E24 and E25).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from bko.evaluate.data import Dataset
from bko.evaluate.direct_arms import (
    COHERENT_ARM,
    DIRECT_ARM,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_KB_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
)
from bko.evaluate.experiment import REAL_ARM, Experiment, Removal
from bko.evaluate.named_run import NamedRun, holdout_slices
from bko.evaluate.runs_diabetes import E6_SETTINGS, E6_SLICES
from bko.evaluate.runs_direct import E23_EMPTY, E23_SYNTHEA, E23_THIN
from bko.generate.messages import SETTINGS, Settings


E24_ARMS: Final[tuple[str, ...]] = ("none", REAL_ARM, DIRECT_ARM, DRAW_ARM)
"""The arms of E24's automatic-codes and UCI runs."""

E24_GROUPS_ARMS: Final[tuple[str, ...]] = ("none", REAL_ARM, DIRECT_ARM, COHERENT_ARM, DRAW_ARM)
"""The arms of E24's `diabetes-groups` runs: `bko-coherent` too, which is `bko-draw` without its
hierarchy draw and its donor floor, for the candidate rule's second condition
(`docs/EVIDENCE.md`, E24)."""

E25_ARMS: Final[tuple[str, ...]] = (
    "none",
    REAL_ARM,
    DIRECT_ARM,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOMAP_ARM,
    DRAW_LOGIC_ARM,
)
"""The arms of E25's emptied `diabetes-groups` and Diabetes runs: every core ablation but
`bko-draw-kb`, which runs on `diabetes-supported` alone, and `bko-draw-nofloor`, which runs
wherever the removal leaves records in its cell."""

E25_THINNED_ARMS: Final[tuple[str, ...]] = (
    "none",
    REAL_ARM,
    DIRECT_ARM,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOMAP_ARM,
    DRAW_LOGIC_ARM,
)
"""`E25_ARMS` with `bko-draw-nofloor` after `bko-draw-nocoherent`: the arms of E25's thinned
`diabetes-groups`, Diabetes and Synthea runs, whose removed cell keeps records under the floor."""

E25_SUPPORTED_ARMS: Final[tuple[str, ...]] = ("none", REAL_ARM, DIRECT_ARM, DRAW_ARM, DRAW_KB_ARM)
"""The arms of E25's emptied `diabetes-supported` run: a frame with no free field, which
`bko-draw-kb` needs, and the one `bko-kb` has a reading on (ADR `research/bko-direct-candidate`)."""

E25_SUPPORTED_THINNED_ARMS: Final[tuple[str, ...]] = (
    "none",
    REAL_ARM,
    DIRECT_ARM,
    DRAW_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_KB_ARM,
)
"""`E25_SUPPORTED_ARMS` with `bko-draw-nofloor` after `bko-draw`: the arms of E25's thinned
`diabetes-supported` run."""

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


E25: Final[Mapping[str, tuple[Experiment, Settings, Dataset]]] = MappingProxyType(
    {
        "groups-thin": (_drawn(E23_THIN, E25_THINNED_ARMS), E6_SETTINGS, Dataset.DIABETES_GROUPS),
        "groups-empty": (_drawn(E23_EMPTY, E25_ARMS), E6_SETTINGS, Dataset.DIABETES_GROUPS),
        "thin": (_drawn(E23_THIN, E25_THINNED_ARMS), E6_SETTINGS, Dataset.DIABETES),
        "empty": (_drawn(E23_EMPTY, E25_ARMS), E6_SETTINGS, Dataset.DIABETES),
        "synthea": (_drawn(E23_SYNTHEA, E25_THINNED_ARMS), SETTINGS, Dataset.SYNTHEA),
        "supported-thin": (
            _drawn(E23_THIN, E25_SUPPORTED_THINNED_ARMS),
            E6_SETTINGS,
            Dataset.DIABETES_SUPPORTED,
        ),
        "supported-empty": (
            _drawn(E23_EMPTY, E25_SUPPORTED_ARMS),
            E6_SETTINGS,
            Dataset.DIABETES_SUPPORTED,
        ),
    }
)
"""E25's runs, by the word each is named with: E23's three experiments with `bko-draw` the
candidate and its core ablations beside it. No arm calls the API, so the ceiling is inert."""


DRAW_RUNS: Final[Mapping[str, NamedRun]] = MappingProxyType(
    {
        key: run
        for entry, runs in (("e24", E24), ("e25", E25))
        for name, (experiment, settings, dataset) in runs.items()
        for key, run in {
            f"{entry}-{name}": NamedRun(experiment, settings, dataset),
            **holdout_slices(experiment, E6_SLICES, settings, dataset, f"{entry}-{name}"),
        }.items()
    }
)
"""E24's named runs, then E25's: each `<entry>-<name>`, then its `E6_SLICES` holdout slices."""
