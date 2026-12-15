"""The comparators' runs: B6's tree ensembles and B5's language models beside `bko-direct`.

`comparator_runs` builds one tool's runs on E12's and E13's frames, and `COMPARATOR_RUNS` holds
B6's `arf` and `forest-diffusion` runs, then B5's `great` and `realtabformer` runs, each tool at
the holdout tier its pilot set (ADRs `research/tree-ensemble-comparators`, Decision 7, and
`research/language-model-comparators`). `bko.evaluate.named_runs.RUNS` names them
(`docs/EVIDENCE.md`, B5 and B6).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from bko.baselines.request import Method
from bko.evaluate.data import Dataset
from bko.evaluate.experiment import DIRECT_ARM, REAL_ARM, Experiment
from bko.evaluate.named_run import NamedRun, holdout_slices
from bko.evaluate.runs_diabetes import E6_SETTINGS
from bko.evaluate.runs_direct import E12_EMPTY, E12_THIN, E13_CONTROLS
from bko.generate.messages import SETTINGS, Settings


FRAMES: Final[Mapping[str, tuple[Experiment, Settings, Dataset]]] = MappingProxyType(
    {
        "thin": (E12_THIN, E6_SETTINGS, Dataset.DIABETES),
        "empty": (E12_EMPTY, E6_SETTINGS, Dataset.DIABETES),
        "synthea": (E13_CONTROLS, SETTINGS, Dataset.SYNTHEA),
    }
)
"""Each comparator family by the word its runs are named with: the experiment whose frame, removal,
fill target and cutoff it keeps, with that run's settings and dataset (`e12-thin`, `e12-empty`
and `e13-controls`)."""


def comparator_runs(
    entry: str, tool: str, *, holdouts: int, slices: int, frames: Sequence[str]
) -> dict[str, NamedRun]:
    """Runs `<entry>-<tool>-<frame>` for each of `frames`, with their `slices` holdout slices.

    Each run is its `FRAMES` experiment with the arms `none`, `real`, `bko-direct` and `tool`,
    `bko-direct` the candidate against `tool` and `none`, no replica, one attempt per request, as
    the out-of-lock contract retries nothing, and holdouts 0 to `holdouts - 1`. Each slice takes
    the next `1/slices` of them in order (`holdout_slices`).

    Raises:
        KeyError: If a frame is not in `FRAMES`.
        ValueError: If `slices` does not divide `holdouts`.
    """
    runs: dict[str, NamedRun] = {}
    for frame in frames:
        base, settings, dataset = FRAMES[frame]
        experiment = replace(
            base,
            arms=("none", REAL_ARM, DIRECT_ARM, tool),
            candidate=DIRECT_ARM,
            comparators=(tool, "none"),
            replica_arms=(),
            attempts=1,
            holdout_seeds=tuple(range(holdouts)),
        )
        name = f"{entry}-{tool}-{frame}"
        runs[name] = NamedRun(experiment, settings, dataset)
        runs |= holdout_slices(experiment, slices, settings, dataset, name)
    return runs


TIERS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {str(Method.ARF): (100, 10), str(Method.FOREST_DIFFUSION): (10, 5)}
)
"""Each tool's holdouts and slices: ARF on 100 holdouts in ten slices, as its pilot on E6 thin
holdout 0 met `100*s <= 48 h`, and ForestDiffusion on holdouts 0 to 9 in five slices, as its
pilot fit passed its 2-hour cap (ADR `research/tree-ensemble-comparators`, Pilot measurements). A
tool's tier holds on all three of its frames."""

LANGUAGE_MODELS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {str(Method.GREAT): (10, 5), str(Method.REALTABFORMER): (10, 5)}
)
"""B5's tools with their holdouts and slices: GReaT and REaLTabFormer each on holdouts 0 to 9 in
five slices, as each pilot fit on E6 thin holdout 0 passed its 2-hour cap (ADR
`research/language-model-comparators`, Pilot measurements). A tool's tier holds on all three of
its frames."""

FAMILIES: Final = (
    *(f"b6-{tool}-{frame}" for tool in TIERS for frame in FRAMES),
    *(f"b5-{tool}-{frame}" for tool in LANGUAGE_MODELS for frame in FRAMES),
)
"""B5's and B6's whole runs, each tool on each frame; `bko.evaluate.reference` reads them against
`bko-direct`."""

COMPARATOR_RUNS: Final[Mapping[str, NamedRun]] = MappingProxyType(
    {
        name: run
        for entry, tiers in (("b6", TIERS), ("b5", LANGUAGE_MODELS))
        for tool, (holdouts, slices) in tiers.items()
        for name, run in comparator_runs(
            entry, tool, holdouts=holdouts, slices=slices, frames=tuple(FRAMES)
        ).items()
    }
)
"""The comparators' runs, `FAMILIES` and their slices: B6's `b6-arf-*` and
`b6-forest-diffusion-*` at their `TIERS` entries, then B5's `b5-great-*` and
`b5-realtabformer-*` at their `LANGUAGE_MODELS` entries, each on `thin`, `empty` and `synthea`.
No arm calls the API, so the ceiling is inert."""
