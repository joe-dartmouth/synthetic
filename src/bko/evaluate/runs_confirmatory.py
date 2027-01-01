"""The confirmatory runs: E26's on SUPPORT2, PhysioNet 2012 and NHAMCS, and E27's on ACS PUMS.

`CELLS` holds each dataset's removed cell, training count, thin fraction and cutoff, as
`python -m bko.evaluate cell` prints them. `CONFIRMATORY_RUNS` holds each dataset's families, whose
arms are every arm of the family that `NOT_RUNNABLE` does not name there:

- `<entry>-<dataset>-<fraction>`: `bko-draw`, the comparators in the lock and the matched controls;
- `<entry>-<dataset>-<tool>`: `bko-draw` beside one generator outside the lock, or, for `tabpfn`,
  the arms that classifier scores, at full removal alone;
- `<entry>-<dataset>-core-<fraction>`: `bko-draw` and its core ablations, `bko-draw-nofloor` among
  them at `thin` alone;
- `<entry>-<dataset>-appendix-<fraction>`: `bko-draw-base` and the appendix variants;
- `<entry>-<dataset>-bko-<fraction>`: `bko-draw` beside the paid `bko`, on the datasets
  `PAID_CEILINGS` names.

`<fraction>` is `empty`, the whole cell removed, or `thin`. `HOLM` holds the contrasts of each
family that Holm's correction covers. `bko.evaluate.named_runs.RUNS` names the runs
(`docs/EVIDENCE.md`, E26 and E27).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from bko.baselines.request import Method, Stratum
from bko.evaluate.classifier import Model
from bko.evaluate.data import Dataset
from bko.evaluate.direct_arms import (
    CAPPED_ARM,
    DIRECT_2_ARM,
    DONOR_ARM,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_KB_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
    HIER_0_ARM,
    HIER_CLOSED_ARM,
    HIER_W_ARM,
    KB_ARM,
    LOGIC_ARM,
    MICRO_ARM,
    NOMAP_ARM,
    POOL_ALL_ARM,
    PRAM_ARM,
    TREE_ARM,
)
from bko.evaluate.experiment import METHOD_ARMS, PRIOR_SHIFT_ARM, REAL_ARM, Experiment, Removal
from bko.evaluate.named_run import BAYES_NET, NamedRun, holdout_slices
from bko.evaluate.runs_comparators import CLASSIFIERS, GENERATORS, TIERS
from bko.evaluate.runs_diabetes import E6_SETTINGS, E6_SLICES
from bko.evaluate.runs_direct import E23_EMPTY, E23_THIN


@dataclass(frozen=True, slots=True)
class ConfirmatoryCell:
    """One confirmatory dataset's removed cell, fixed from its training counts.

    Attributes:
        entry: The register entry its runs are named under.
        token: The word its runs are named with; a run name holds no digit after its entry.
        cell: The removed cell.
        count: The cell's training records, every run's `fill_to`, which `expected-size` leaves
            inert.
        thin: The share of them a thin run removes.
        cutoff: The training prevalence, at or above which a record is called positive.
    """

    entry: str
    token: str
    cell: Stratum
    count: int
    thin: float
    cutoff: float


CELLS: Final[Mapping[Dataset, ConfirmatoryCell]] = MappingProxyType(
    {
        Dataset.SUPPORT2: ConfirmatoryCell(
            "e26", "support", ("65-79", "male", 1), 420, 0.953, 0.2591
        ),
        Dataset.PHYSIONET2012: ConfirmatoryCell(
            "e26", "physionet", ("65-79", "male", 1), 256, 0.922, 0.1422
        ),
        Dataset.NHAMCS: ConfirmatoryCell(
            "e26", "nhamcs", (">=65", "female", 1), 408, 0.951, 0.1324
        ),
        Dataset.ACS: ConfirmatoryCell("e27", "acs", ("30-44", "male", 1), 3674, 0.995, 0.5852),
    }
)
"""Each confirmatory dataset's removed cell (ADR `research/confirmatory-dataset-selection`): the
health datasets, E26's, then ACS PUMS, E27's."""

FRACTIONS: Final = ("empty", "thin")
"""The two removals by the word a run is named with; `empty` runs and is read first."""

COMPARATORS: Final[tuple[str, ...]] = (
    *METHOD_ARMS,
    BAYES_NET,
    str(Method.TABDDPM),
    str(Method.LABEL_BOOTSTRAP),
    PRIOR_SHIFT_ARM,
    str(Method.HB_MARGINALS),
    str(Method.EB_MARGINALS),
)
"""The comparators in the lock, `none` first, then the four matched controls."""

TOOLS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    dict(TIERS)
    | {tool: (holdouts, slices) for (_, tool), (holdouts, slices, _) in GENERATORS.items()}
)
"""Each generator outside the lock with its holdouts and slices, the tier its pilot set
(`bko.evaluate.runs_comparators`)."""

CORE: Final[tuple[str, ...]] = (
    DRAW_BASE_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOMAP_ARM,
    DRAW_LOGIC_ARM,
    DRAW_KB_ARM,
)
"""The core ablations of `bko-draw` that run at both fractions (`docs/RESEARCH.md`, Ablations and
comparators)."""

THIN_CORE: Final[tuple[str, ...]] = (*CORE, DRAW_NOFLOOR_ARM)
"""A thin core run's ablations: `CORE` and `bko-draw-nofloor`, which reads the donor floor. A whole
removal leaves it out: in a run that flags the emptied cell alone its fill is `bko-draw`'s bytes."""

APPENDIX: Final[tuple[str, ...]] = (
    CAPPED_ARM,
    MICRO_ARM,
    TREE_ARM,
    HIER_0_ARM,
    HIER_CLOSED_ARM,
    PRAM_ARM,
    DONOR_ARM,
    POOL_ALL_ARM,
    LOGIC_ARM,
    KB_ARM,
    NOMAP_ARM,
)
"""The appendix variants of `bko-direct`'s draw (`docs/RESEARCH.md`, Ablations and
comparators)."""

_HIERARCHY_ARMS: Final = (HIER_0_ARM, HIER_W_ARM, HIER_CLOSED_ARM, DIRECT_2_ARM)
"""The arms that draw a broad concept given its one narrow concept."""

_SEVERAL: Final = (
    "some broad concepts each hold more than one narrow concept; one is drawn given a single"
    " narrow concept"
)
"""The refusal that names a frame's broad concepts over several narrow ones, in a whole sentence."""

_FREE_FIELDS: Final[Mapping[Dataset, str]] = MappingProxyType(
    {
        Dataset.SUPPORT2: "num.co",
        Dataset.PHYSIONET2012: "ICUType",
        Dataset.NHAMCS: "ETOHAB",
        Dataset.ACS: "COW",
    }
)
"""The first free field of each frame, which stops an arm that draws from K alone."""

NOT_RUNNABLE: Final[Mapping[tuple[Dataset, str], str]] = MappingProxyType(
    {
        (dataset, arm): (
            "a conditional draw needs an is_a pair among the drawn concepts, and none joins"
            if dataset is Dataset.PHYSIONET2012
            else _SEVERAL
        )
        for dataset in CELLS
        for arm in _HIERARCHY_ARMS
    }
    | {
        (dataset, arm): f"{field} is a free field, which K gives no value"
        for dataset, field in _FREE_FIELDS.items()
        for arm in (KB_ARM, DRAW_KB_ARM)
    }
    | {
        (Dataset.PHYSIONET2012, TREE_ARM): (
            "the field rows of dataset physionet2012 hold no tree field of frame physionet2012"
        )
    }
    | {
        (Dataset.ACS, arm): (
            "a component of 13 concepts, OCCO:11900000 first, is above 12; its assignments are"
            " not enumerated"
        )
        for arm in (LOGIC_ARM, DRAW_LOGIC_ARM)
    }
    | {
        (Dataset.ACS, str(Method.HB_MARGINALS)): (
            "OCCP and POBP each imply more free parameters than the multilevel fit admits"
        ),
        (Dataset.ACS, str(Method.CUTS)): (
            "every is_a pair joins two codes of the single-valued OCCP, so each implication would"
            " forbid the narrow occupation"
        ),
        (Dataset.NHAMCS, str(Method.TABSYN)): (
            "one record alone carries some diagnosis codes, so no selection split leaves every"
            " code in the training rows"
        ),
    }
)
"""Each arm that cannot run on a confirmatory dataset, with its reason. No confirmatory run holds
one there. The direct arms are those `bko.evaluate.direct` refuses when it plans them, each reason
the refusal's own words less the frame or concepts it opens with, `_SEVERAL` completed to read
alone; the other three are limits of the arms' own code."""

PAID_ARM: Final = "bko"
"""The paid ablation: the Messages arm guided by per-subgroup gaps."""

PAID_CEILINGS: Final[Mapping[tuple[Dataset, str], float]] = MappingProxyType(
    {
        (Dataset.SUPPORT2, "empty"): 18.06,
        (Dataset.SUPPORT2, "thin"): 16.47,
        (Dataset.PHYSIONET2012, "empty"): 10.89,
        (Dataset.PHYSIONET2012, "thin"): 9.63,
    }
)
"""Each paid run's spend ceiling in USD: 1.25 times its estimate, to the cent. The estimate is the
rows `expected-size` asks over the 100 holdouts, times the tokens E6's reruns billed per requested
row at the same kind of removal, times the registered rates of 0.10 USD input and 0.50 USD output
per million tokens (`docs/EVIDENCE.md`, E26). A later change of the model's row in
`bko.generate.spend.PRICES` moves no ceiling (ADR `research/e1-evaluation-protocol`)."""


def _runnable(dataset: Dataset, arms: tuple[str, ...]) -> tuple[str, ...]:
    """`arms` less those `NOT_RUNNABLE` names on `dataset`."""
    return tuple(arm for arm in arms if (dataset, arm) not in NOT_RUNNABLE)


def _prefix(dataset: Dataset) -> str:
    """What each of `dataset`'s run names starts with, such as `e26-support`."""
    held = CELLS[dataset]
    return f"{held.entry}-{held.token}"


@dataclass(frozen=True, slots=True)
class _Whole:
    """One whole run: its name, dataset, experiment and slice count, 0 for an unsliced run.

    `family` holds the arms its family names, those `NOT_RUNNABLE` leaves out included.
    """

    name: str
    dataset: Dataset
    experiment: Experiment
    slices: int
    family: tuple[str, ...] = ()

    def runs(self) -> dict[str, NamedRun]:
        """The whole run at `E6_SETTINGS`, then its holdout slices."""
        found = {self.name: NamedRun(self.experiment, E6_SETTINGS, self.dataset)}
        if self.slices:
            found |= holdout_slices(
                self.experiment, self.slices, E6_SETTINGS, self.dataset, self.name
            )
        return found


def _removing(
    dataset: Dataset, fraction: str, *, candidate: str, arms: tuple[str, ...]
) -> Experiment:
    """E23's run with `dataset`'s cell removed: `candidate` against those of `arms` that run.

    `none` and `real` are arms of every run, and `none` a comparator.
    """
    held = CELLS[dataset]
    base, share = (E23_EMPTY, 1.0) if fraction == "empty" else (E23_THIN, held.thin)
    others = tuple(arm for arm in _runnable(dataset, arms) if arm != "none")
    return replace(
        base,
        arms=("none", REAL_ARM, candidate, *others),
        candidate=candidate,
        comparators=(*others, "none"),
        removal=Removal(held.cell, share),
        fill_to=held.count,
        cutoff=held.cutoff,
    )


def _free(
    dataset: Dataset,
    family: str,
    candidate: str,
    arms: tuple[str, ...],
    *,
    thin: tuple[str, ...] | None = None,
) -> Iterator[_Whole]:
    """`dataset`'s runs of `family` at both fractions, each on E23's holdouts in ten slices.

    `thin` holds the thin run's arms where they are not the whole removal's, `arms`.
    """
    for fraction in FRACTIONS:
        held = arms if thin is None or fraction == "empty" else thin
        experiment = _removing(dataset, fraction, candidate=candidate, arms=held)
        name = f"{_prefix(dataset)}{family}-{fraction}"
        yield _Whole(name, dataset, experiment, E6_SLICES, held)


def _outside_lock(dataset: Dataset) -> Iterator[_Whole]:
    """`dataset`'s run of each tool outside the lock, at full removal and one attempt a request.

    Each is on its tool's tier of holdouts and slices. A generator is an arm; a classifier is none,
    and scores the arms its run holds (`bko.evaluate.panel.EXTRA`).
    """
    tiers: list[tuple[str, tuple[str, ...], tuple[int, int]]] = [
        (tool, (tool,), TOOLS[tool]) for tool in _runnable(dataset, tuple(TOOLS))
    ]
    tiers += [(str(model), (), tier) for model, tier in CLASSIFIERS.items()]
    for tool, arms, (holdouts, slices) in tiers:
        experiment = replace(
            _removing(dataset, "empty", candidate=DRAW_ARM, arms=arms),
            attempts=1,
            holdout_seeds=tuple(range(holdouts)),
        )
        yield _Whole(f"{_prefix(dataset)}-{tool}", dataset, experiment, slices)


def _paid(dataset: Dataset) -> Iterator[_Whole]:
    """`dataset`'s paid runs, each unsliced at its ceiling; none where `PAID_CEILINGS` has none."""
    for fraction in FRACTIONS:
        ceiling = PAID_CEILINGS.get((dataset, fraction))
        if ceiling is not None:
            experiment = _removing(dataset, fraction, candidate=DRAW_ARM, arms=(PAID_ARM,))
            paid = replace(experiment, spend_ceiling=ceiling)
            yield _Whole(f"{_prefix(dataset)}-{PAID_ARM}-{fraction}", dataset, paid, 0)


def _wholes(dataset: Dataset) -> Iterator[_Whole]:
    """Every whole run of `dataset`, family by family."""
    yield from _free(dataset, "", DRAW_ARM, COMPARATORS)
    yield from _outside_lock(dataset)
    yield from _free(dataset, "-core", DRAW_ARM, CORE, thin=THIN_CORE)
    yield from _free(dataset, "-appendix", DRAW_BASE_ARM, APPENDIX)
    yield from _paid(dataset)


_WHOLES: Final = tuple(whole for dataset in CELLS for whole in _wholes(dataset))

CONFIRMATORY_RUNS: Final[Mapping[str, NamedRun]] = MappingProxyType(
    {name: run for whole in _WHOLES for name, run in whole.runs().items()}
)
"""Every confirmatory run, dataset by dataset, each whole run before its holdout slices. Each is
E23's run, its quota rule `expected-size`, with its dataset's cell removed. The free runs' ceilings
are inert; a paid run's is `PAID_CEILINGS`'."""

LEFT_OUT: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        name: MappingProxyType(left)
        for whole in _WHOLES
        if (
            left := {
                arm: NOT_RUNNABLE[whole.dataset, arm]
                for arm in whole.family
                if (whole.dataset, arm) in NOT_RUNNABLE
            }
        )
        for name in whole.runs()
    }
)
"""Each confirmatory run, slices included, that leaves out an arm of its family, with each such arm
and its `NOT_RUNNABLE` reason, which `score` logs. A tool outside the lock that cannot run has no
run."""

CONFIRMATORY_CLASSIFIERS: Final[Mapping[str, Model]] = MappingProxyType(
    {f"{_prefix(dataset)}-{model}": model for dataset in CELLS for model in CLASSIFIERS}
)
"""Each whole run a classifier outside the lock scores, with the model `panel` adds for it and its
slices (`bko.evaluate.panel.EXTRA`)."""

CONFIRMATORY_REFERENCE: Final[Mapping[str, str]] = MappingProxyType(
    {whole.name: whole.experiment.candidate for whole in _WHOLES}
)
"""Each whole run's reference arm for privacy (`bko.evaluate.reference`), its candidate: `bko-draw`,
or `bko-draw-base` for the appendix variants."""

type Contrast = tuple[str, str, str]
"""A whole run of `CONFIRMATORY_RUNS`, an arm of it and the arm it is read against."""

HEALTH: Final = tuple(dataset for dataset in CELLS if dataset is not Dataset.ACS)
"""The health datasets, whose comparator contrasts share a family at each fraction."""

_NO_PAIR: Final = frozenset({Dataset.PHYSIONET2012, Dataset.ACS})
"""The datasets on which `bko-draw` keeps no `is_a` pair. `docs/RESEARCH.md`, section 11, says which
core contrasts that leaves out of a family."""


def _against(dataset: Dataset, fraction: str) -> tuple[Contrast, ...]:
    """`bko-draw` minus each comparator of `dataset` at `fraction`, outside the lock included."""
    prefix = _prefix(dataset)
    held = [(f"{prefix}-{fraction}", DRAW_ARM, arm) for arm in _runnable(dataset, COMPARATORS)]
    if fraction == "empty":
        held += [(f"{prefix}-{tool}", DRAW_ARM, tool) for tool in _runnable(dataset, tuple(TOOLS))]
    return tuple(held)


def _core(dataset: Dataset, fraction: str) -> tuple[Contrast, ...]:
    """`bko-draw` minus each core ablation of `dataset` at `fraction` whose contrast no draw fixes.

    On a dataset of `_NO_PAIR` the draw fixes `bko-draw-nohier`'s contrast and, in a whole removal,
    `bko-draw-nocoherent`'s.
    """
    whole = fraction == "empty"
    fixed: tuple[str, ...] = ()
    if dataset in _NO_PAIR:
        fixed = (DRAW_NOHIER_ARM, DRAW_NOCOHERENT_ARM) if whole else (DRAW_NOHIER_ARM,)
    return tuple(
        (f"{_prefix(dataset)}-core-{fraction}", DRAW_ARM, arm)
        for arm in _runnable(dataset, CORE if whole else THIN_CORE)
        if arm not in fixed
    )


HOLM: Final[Mapping[str, tuple[Contrast, ...]]] = MappingProxyType(
    {
        f"comparators-{fraction}": tuple(
            contrast for dataset in HEALTH for contrast in _against(dataset, fraction)
        )
        for fraction in FRACTIONS
    }
    | {
        str(model): tuple((f"{_prefix(dataset)}-{model}", DRAW_ARM, "none") for dataset in HEALTH)
        for model in CLASSIFIERS
    }
    | {
        f"core-{CELLS[dataset].token}-{fraction}": _core(dataset, fraction)
        for dataset in HEALTH
        for fraction in FRACTIONS
    }
    | {
        f"paid-{fraction}": tuple(
            (f"{_prefix(dataset)}-{PAID_ARM}-{fraction}", DRAW_ARM, PAID_ARM)
            for dataset, held in PAID_CEILINGS
            if held == fraction
        )
        for fraction in FRACTIONS
    }
    | {f"acs-{fraction}": _against(Dataset.ACS, fraction) for fraction in FRACTIONS}
    | {f"acs-core-{fraction}": _core(Dataset.ACS, fraction) for fraction in FRACTIONS}
)
"""The contrasts of each family Holm's correction covers, by family, each the arm minus the arm it
is read against: on recall, or on `recall-tabpfn` for the family `tabpfn`. `paired --holm-family`
takes a family by its name: its length is Holm's size, whatever finished. The `acs` families are
exploratory. A contrast no family holds is descriptive (`docs/RESEARCH.md`, section 11)."""
