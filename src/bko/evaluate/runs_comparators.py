"""The comparators' runs: B6's, B4's and B5's tools beside `bko-direct`.

`comparator_runs` builds one generator's runs on E12's and E13's frames, and `classifier_runs` one
classifier's, whose arms are `none`, `real` and `bko-direct`. `COMPARATOR_RUNS` holds B6's `arf`
and `forest-diffusion` runs, then B4's `tabsyn` and `cuts` runs, B5's `great` and
`realtabformer` runs and B4's `tabpfn` runs, each tool at the holdout tier its pilot set (ADRs
`research/tree-ensemble-comparators`, Decision 7, `research/modern-comparators` and
`research/language-model-comparators`). `bko.evaluate.named_runs.RUNS` names them
(`docs/EVIDENCE.md`, B4, B5 and B6).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from bko.baselines.request import Method
from bko.evaluate.classifier import Model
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


def _runs(
    name: str, experiment: Experiment, settings: Settings, dataset: Dataset, slices: int
) -> dict[str, NamedRun]:
    """`experiment` as the whole run `name`, then its `slices` holdout slices."""
    return {name: NamedRun(experiment, settings, dataset)} | holdout_slices(
        experiment, slices, settings, dataset, name
    )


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
        runs |= _runs(f"{entry}-{tool}-{frame}", experiment, settings, dataset, slices)
    return runs


def classifier_runs(
    entry: str, model: Model, *, holdouts: int, slices: int, frames: Sequence[str]
) -> dict[str, NamedRun]:
    """Runs `<entry>-<model>-<frame>` for each of `frames`, which `panel` reads under `model`.

    Each run is its `FRAMES` experiment with the arms `none`, `real` and `bko-direct`,
    `bko-direct` the candidate against `none`, no replica, one attempt per request and holdouts 0
    to `holdouts - 1`, cut into `slices` slices as `comparator_runs` cuts them. Its whole run is a
    key of `bko.evaluate.panel.EXTRA`, which adds `model` to the panel.

    Raises:
        KeyError: If a frame is not in `FRAMES`.
        ValueError: If `slices` does not divide `holdouts`.
    """
    runs: dict[str, NamedRun] = {}
    for frame in frames:
        base, settings, dataset = FRAMES[frame]
        experiment = replace(
            base,
            arms=("none", REAL_ARM, DIRECT_ARM),
            candidate=DIRECT_ARM,
            comparators=("none",),
            replica_arms=(),
            attempts=1,
            holdout_seeds=tuple(range(holdouts)),
        )
        runs |= _runs(f"{entry}-{model}-{frame}", experiment, settings, dataset, slices)
    return runs


TIERS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {str(Method.ARF): (100, 10), str(Method.FOREST_DIFFUSION): (10, 5)}
)
"""Each tool's holdouts and slices: ARF on 100 holdouts in ten slices, as its pilot on E6 thin
holdout 0 met `100*s <= 48 h`, and ForestDiffusion on holdouts 0 to 9 in five slices, as its
pilot fit passed its 2-hour cap (ADR `research/tree-ensemble-comparators`, Pilot measurements). A
tool's tier holds on all three of its frames."""

GENERATORS: Final[Mapping[str, tuple[int, int, tuple[str, ...]]]] = MappingProxyType(
    {
        str(Method.TABSYN): (10, 5, ("thin", "empty", "synthea")),
        str(Method.CUTS): (10, 5, ("thin", "empty")),
    }
)
"""B4's generators with their holdouts, slices and frames: TabSyn and CuTS each on holdouts 0 to
9 in five slices, as each pilot fit on E6 thin holdout 0 passed its 2-hour cap; TabSyn on all
three frames and CuTS on E6's two, the frame its constraints state (ADR
`research/modern-comparators`, Pilot measurements)."""

CLASSIFIERS: Final[Mapping[Model, tuple[int, int]]] = MappingProxyType({Model.TABPFN: (100, 10)})
"""B4's classifiers with their holdouts and slices: TabPFN on 100 holdouts in ten slices, on all
three frames. A holdout fits it three times, on `none`'s, `real`'s and `bko-direct`'s training
sets, so its `s` is about three times the pilot's 169.1 s on E6 thin holdout 0's `none` set, and
`100*s` of about 14 h meets `100*s <= 48 h` (ADR `research/modern-comparators`, Pilot
measurements)."""

CLASSIFIER_FAMILIES: Final[Mapping[str, Model]] = MappingProxyType(
    {f"b4-{model}-{frame}": model for model in CLASSIFIERS for frame in FRAMES}
)
"""Each classifier's whole runs, `b4-<model>-<frame>`, with the model `panel` adds for them and
their slices (`bko.evaluate.panel.EXTRA`)."""

LANGUAGE_MODELS: Final[Mapping[str, tuple[int, int, tuple[str, ...]]]] = MappingProxyType(
    {
        str(Method.GREAT): (10, 5, tuple(FRAMES)),
        str(Method.REALTABFORMER): (10, 5, tuple(FRAMES)),
    }
)
"""B5's generators with their holdouts, slices and frames: GReaT and REaLTabFormer each on
holdouts 0 to 9 in five slices, as each pilot fit on E6 thin holdout 0 passed its 2-hour cap, on
all three frames (ADR `research/language-model-comparators`, Pilot measurements)."""

FAMILIES: Final = (
    *(f"b6-{tool}-{frame}" for tool in TIERS for frame in FRAMES),
    *(f"b4-{tool}-{frame}" for tool, (_, _, frames) in GENERATORS.items() for frame in frames),
    *(f"b5-{tool}-{frame}" for tool, (_, _, frames) in LANGUAGE_MODELS.items() for frame in frames),
    *CLASSIFIER_FAMILIES,
)
"""B4's, B5's and B6's whole runs, each tool on each of its frames; `bko.evaluate.reference` reads
them against `bko-direct`."""

COMPARATOR_RUNS: Final[Mapping[str, NamedRun]] = MappingProxyType(
    {
        name: run
        for tool, (holdouts, slices) in TIERS.items()
        for name, run in comparator_runs(
            "b6", tool, holdouts=holdouts, slices=slices, frames=tuple(FRAMES)
        ).items()
    }
    | {
        name: run
        for tool, (holdouts, slices, frames) in GENERATORS.items()
        for name, run in comparator_runs(
            "b4", tool, holdouts=holdouts, slices=slices, frames=frames
        ).items()
    }
    | {
        name: run
        for tool, (holdouts, slices, frames) in LANGUAGE_MODELS.items()
        for name, run in comparator_runs(
            "b5", tool, holdouts=holdouts, slices=slices, frames=frames
        ).items()
    }
    | {
        name: run
        for model, (holdouts, slices) in CLASSIFIERS.items()
        for name, run in classifier_runs(
            "b4", model, holdouts=holdouts, slices=slices, frames=tuple(FRAMES)
        ).items()
    }
)
"""The comparators' runs, `FAMILIES` and their slices: B6's `b6-arf-*` and
`b6-forest-diffusion-*` at their `TIERS` entries, then B4's `b4-tabsyn-*` and `b4-cuts-*` at
their `GENERATORS` entries, B5's `b5-great-*` and `b5-realtabformer-*` at their `LANGUAGE_MODELS`
entries, and B4's `b4-tabpfn-*` at its `CLASSIFIERS` entry. No arm calls the API, so the ceiling
is inert."""
