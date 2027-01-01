"""E26 and E27: the confirmatory runs, held to literal values before any of them scores.

Nothing here fits, draws or scores, and no test reads `data/`: the frames come from fixtures.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from pathlib import Path
from typing import Final

import pytest

from bko.datasets.sources import Source
from bko.evaluate.classifier import Model
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, load
from bko.evaluate.direct_arms import DIRECT_ARMS
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PAID_ARMS, Removal
from bko.evaluate.named_runs import RUNS, wholes_of
from bko.evaluate.panel import EXTRA
from bko.evaluate.prepare import require_cells
from bko.evaluate.queue_jobs import READINGS, plan
from bko.evaluate.reference import REFERENCE, reference_of
from bko.evaluate.run import ARMS
from bko.evaluate.runs_confirmatory import (
    CELLS,
    CONFIRMATORY_CLASSIFIERS,
    CONFIRMATORY_RUNS,
    HOLM,
    LEFT_OUT,
    NOT_RUNNABLE,
)
from bko.gaps.quota import QuotaRule
from bko.generate.messages import Level, Settings
from bko.generate.spend import PRICES, Price
from bko.ontology.catalog import CATALOG
from tests._acs_fixtures import acs_archive
from tests._corpus import REPO_ROOT
from tests._datasets_fixtures import pin
from tests._named_run_keys import LETTERS
from tests._nhamcs_fixtures import nhamcs_archive
from tests._ontology_fixtures import RoutingOpener
from tests._physionet2012_fixtures import built
from tests._support2_fixtures import support2_archive
from tests.test_evaluate_confirmatory_cells_pinned import CELLS as PINNED_CELLS
from tests.test_evaluate_confirmatory_cells_pinned import REQUESTED_ROWS
from tests.test_generate_draw_pinned import PLANS, REFUSED


WHOLES: Final = (
    "e26-support-empty",
    "e26-support-thin",
    "e26-support-arf",
    "e26-support-forest-diffusion",
    "e26-support-tabsyn",
    "e26-support-cuts",
    "e26-support-great",
    "e26-support-realtabformer",
    "e26-support-tabpfn",
    "e26-support-core-empty",
    "e26-support-core-thin",
    "e26-support-appendix-empty",
    "e26-support-appendix-thin",
    "e26-support-bko-empty",
    "e26-support-bko-thin",
    "e26-physionet-empty",
    "e26-physionet-thin",
    "e26-physionet-arf",
    "e26-physionet-forest-diffusion",
    "e26-physionet-tabsyn",
    "e26-physionet-cuts",
    "e26-physionet-great",
    "e26-physionet-realtabformer",
    "e26-physionet-tabpfn",
    "e26-physionet-core-empty",
    "e26-physionet-core-thin",
    "e26-physionet-appendix-empty",
    "e26-physionet-appendix-thin",
    "e26-physionet-bko-empty",
    "e26-physionet-bko-thin",
    "e26-nhamcs-empty",
    "e26-nhamcs-thin",
    "e26-nhamcs-arf",
    "e26-nhamcs-forest-diffusion",
    "e26-nhamcs-cuts",
    "e26-nhamcs-great",
    "e26-nhamcs-realtabformer",
    "e26-nhamcs-tabpfn",
    "e26-nhamcs-core-empty",
    "e26-nhamcs-core-thin",
    "e26-nhamcs-appendix-empty",
    "e26-nhamcs-appendix-thin",
    "e27-acs-empty",
    "e27-acs-thin",
    "e27-acs-arf",
    "e27-acs-forest-diffusion",
    "e27-acs-tabsyn",
    "e27-acs-great",
    "e27-acs-realtabformer",
    "e27-acs-tabpfn",
    "e27-acs-core-empty",
    "e27-acs-core-thin",
    "e27-acs-appendix-empty",
    "e27-acs-appendix-thin",
)
"""Every whole confirmatory run, in `RUNS`' order."""

FRAMES: Final = {
    "e26-support": (Dataset.SUPPORT2, ("65-79", "male", 1), 420, 0.953, 0.2591),
    "e26-physionet": (Dataset.PHYSIONET2012, ("65-79", "male", 1), 256, 0.922, 0.1422),
    "e26-nhamcs": (Dataset.NHAMCS, (">=65", "female", 1), 408, 0.951, 0.1324),
    "e27-acs": (Dataset.ACS, ("30-44", "male", 1), 3674, 0.995, 0.5852),
}
"""Each dataset's name prefix: dataset, removed cell, training count, thin fraction and cutoff."""

CONTROLS_AND_BASELINES: Final = (
    *("class-weight", "smote", "adasyn", "ctgan", "tvae", "bayes-net", "tabddpm"),
    *("label-bootstrap", "prior-shift", "hb-marginals", "eb-marginals"),
)
ACS_CONTROLS_AND_BASELINES: Final = (
    *("class-weight", "smote", "adasyn", "ctgan", "tvae", "bayes-net", "tabddpm"),
    *("label-bootstrap", "prior-shift", "eb-marginals"),
)

CORE: Final = (
    *("bko-draw-base", "bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nomap"),
    "bko-draw-logic",
)
ACS_CORE: Final = ("bko-draw-base", "bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nomap")
NOFLOOR: Final = "bko-draw-nofloor"
"""The floor's ablation, an arm of the thin core runs alone: at 1.0 it draws `bko-draw`'s bytes."""

APPENDIX: Final = {
    "e26-support": (
        *("bko-capped", "bko-micro", "bko-tree", "bko-direct-pram", "bko-donor", "bko-pool-all"),
        *("bko-logic", "bko-nomap"),
    ),
    "e26-physionet": (
        *("bko-capped", "bko-micro", "bko-direct-pram", "bko-donor", "bko-pool-all"),
        *("bko-logic", "bko-nomap"),
    ),
    "e26-nhamcs": (
        *("bko-capped", "bko-micro", "bko-tree", "bko-direct-pram", "bko-donor", "bko-pool-all"),
        *("bko-logic", "bko-nomap"),
    ),
    "e27-acs": (
        *("bko-capped", "bko-micro", "bko-tree", "bko-direct-pram", "bko-donor", "bko-pool-all"),
        "bko-nomap",
    ),
}

TOOLS: Final = {
    "arf": (100, "abcdefghij"),
    "forest-diffusion": (10, "abcde"),
    "tabsyn": (10, "abcde"),
    "cuts": (10, "abcde"),
    "great": (10, "ab"),
    "realtabformer": (10, "ab"),
}
"""Each generator outside the lock with its holdout count and slice letters."""

CEILINGS: Final = {
    "e26-support-bko-empty": 18.06,
    "e26-support-bko-thin": 16.47,
    "e26-physionet-bko-empty": 10.89,
    "e26-physionet-bko-thin": 9.63,
}
"""Each paid run's spend ceiling, in USD."""

REGISTERED_INPUT: Final = 0.10
REGISTERED_OUTPUT: Final = 0.50
"""`claude-haiku-5-5`'s registered rates in USD per million tokens, which the ceilings are at."""

PAID_SETTINGS: Final = Settings(
    model="claude-haiku-5-5", effort="medium", max_tokens=32000, per_call=20, guidance=Level.SUMMARY
)


@dataclasses.dataclass(frozen=True)
class Expected:
    """What a whole run holds: its arms beside `none` and `real`, and its holdouts and slices."""

    candidate: str
    others: tuple[str, ...]
    fraction: str
    holdouts: int = 100
    letters: str = LETTERS
    attempts: int = 5


def _expected(prefix: str) -> dict[str, Expected]:
    """Every whole run of the dataset `prefix` names, from the literals above."""
    acs = prefix == "e27-acs"
    main = ACS_CONTROLS_AND_BASELINES if acs else CONTROLS_AND_BASELINES
    core = ACS_CORE if acs else CORE
    unfit = {"e26-nhamcs": "tabsyn", "e27-acs": "cuts"}.get(prefix)
    found = {
        f"{prefix}-{fraction}": Expected("bko-draw", main, fraction)
        for fraction in ("empty", "thin")
    }
    for tool, (holdouts, letters) in TOOLS.items():
        if tool != unfit:
            found[f"{prefix}-{tool}"] = Expected("bko-draw", (tool,), "empty", holdouts, letters, 1)
    found[f"{prefix}-tabpfn"] = Expected("bko-draw", (), "empty", attempts=1)
    for fraction in ("empty", "thin"):
        ablations = core if fraction == "empty" else (*core, NOFLOOR)
        found[f"{prefix}-core-{fraction}"] = Expected("bko-draw", ablations, fraction)
        found[f"{prefix}-appendix-{fraction}"] = Expected(
            "bko-draw-base", APPENDIX[prefix], fraction
        )
        if prefix in {"e26-support", "e26-physionet"}:
            found[f"{prefix}-bko-{fraction}"] = Expected("bko-draw", ("bko",), fraction, letters="")
    return found


EXPECTED: Final = {name: run for prefix in FRAMES for name, run in _expected(prefix).items()}


def _prefix(name: str) -> str:
    return "-".join(name.split("-")[:2])


def test_confirmatory_whole_run_names():
    wholes = tuple(name for name in CONFIRMATORY_RUNS if not wholes_of(name))
    assert wholes == WHOLES
    assert set(WHOLES) == set(EXPECTED)
    names = [f"{name}{letter}" for name in WHOLES for letter in ("", *EXPECTED[name].letters)]
    assert list(CONFIRMATORY_RUNS) == names
    assert [name for name in RUNS if name.startswith(("e26", "e27"))] == names


@pytest.mark.parametrize("name", WHOLES)
def test_each_run_holds_its_literals(name: str):
    run, expected = RUNS[name], EXPECTED[name]
    dataset, cell, count, thin, cutoff = FRAMES[_prefix(name)]
    experiment = run.experiment
    assert run.dataset is dataset
    assert run.settings == PAID_SETTINGS
    assert experiment.candidate == expected.candidate
    assert experiment.arms == ("none", "real", expected.candidate, *expected.others)
    assert experiment.comparators == (*expected.others, "none")
    assert experiment.holdout_seeds == tuple(range(expected.holdouts))
    assert experiment.quota_rule is QuotaRule.EXPECTED
    assert experiment.removal == Removal(cell, 1.0 if expected.fraction == "empty" else thin)
    assert (experiment.threshold, experiment.fill_to, experiment.cutoff) == (20, count, cutoff)
    assert (experiment.replica_arms, experiment.replica_rows, experiment.criteria) == ((), None, ())
    assert not experiment.decontaminate
    assert experiment.attempts == expected.attempts


@pytest.mark.parametrize("name", WHOLES)
def test_each_runs_slices_partition_its_holdouts(name: str):
    whole, expected = RUNS[name], EXPECTED[name]
    seeds: list[int] = []
    for letter in expected.letters:
        part = RUNS[f"{name}{letter}"]
        assert wholes_of(f"{name}{letter}") == {name}
        seeds += part.experiment.holdout_seeds
    assert seeds == (list(whole.experiment.holdout_seeds) if expected.letters else [])


def test_no_two_whole_runs_hold_equal_experiments():
    held = [RUNS[name].experiment for name in WHOLES]
    assert len(set(held)) == len(held)


def test_only_the_paid_runs_hold_a_paid_arm_each_at_its_ceiling():
    paid = {n: RUNS[n] for n in CONFIRMATORY_RUNS if PAID_ARMS & set(RUNS[n].experiment.arms)}
    assert {name: run.experiment.spend_ceiling for name, run in paid.items()} == CEILINGS
    assert {run.settings.model for run in paid.values()} == {"claude-haiku-5-5"}


@pytest.mark.parametrize(
    ("name", "tokens_in", "tokens_out"),
    [
        ("e26-support-bko-empty", 393.8, 599.4),
        ("e26-support-bko-thin", 285.9, 590.4),
        ("e26-physionet-bko-empty", 393.8, 599.4),
        ("e26-physionet-bko-thin", 285.9, 590.4),
    ],
)
def test_each_ceiling_is_its_estimate_and_a_quarter(name, tokens_in, tokens_out):
    """The rows `expected-size` asks over 100 holdouts, at the tokens E6's reruns billed per row.

    The rates are the registered ones, so a later price edit moves no ceiling here. A
    `--releases` test derives `REQUESTED_ROWS` from the training counts.
    """
    assert set(REQUESTED_ROWS) == set(CEILINGS)
    rows = REQUESTED_ROWS[name]
    estimate = rows * (tokens_in * REGISTERED_INPUT + tokens_out * REGISTERED_OUTPUT) / 1e6
    assert RUNS[name].experiment.spend_ceiling == round(1.25 * estimate, 2)


def test_the_registered_rates_are_todays():
    price: Price = PRICES["claude-haiku-5-5"]
    assert (price.input, price.output) == (REGISTERED_INPUT, REGISTERED_OUTPUT), (
        "a price change after the tag `registration/confirmatory` moves no registered ceiling: "
        "delete this test and edit neither the registered rates nor a ceiling"
    )


def test_the_cells_are_those_the_cell_command_prints():
    printed = {
        str(dataset): ",".join(
            (
                *(str(dataset), *map(str, held.cell), str(held.count)),
                *(f"{held.thin:.3f}", f"{held.cutoff:.4f}"),
            )
        )
        for dataset, held in CELLS.items()
    }
    assert {name: f"{row}," for name, row in printed.items()} == PINNED_CELLS


FULL_SET: Final = frozenset(
    {
        *("none", *CONTROLS_AND_BASELINES, *TOOLS),
        *(*CORE, NOFLOOR, "bko-draw-kb"),
        *("bko-capped", "bko-micro", "bko-tree", "bko-hier-0", "bko-hier-closed"),
        *("bko-direct-pram", "bko-donor", "bko-pool-all", "bko-logic", "bko-kb", "bko-nomap"),
        *("bko-direct-2", "bko-hier-w"),
    }
)
"""The comparators, the core ablations, the appendix variants and the two arms recorded not
runnable because ADR `research/bko-direct-candidate` and E23 name them."""


@pytest.mark.parametrize("prefix", list(FRAMES))
def test_registered_arms_plus_not_runnable_is_the_full_set(prefix: str):
    dataset = FRAMES[prefix][0]
    names = [name for name in CONFIRMATORY_RUNS if RUNS[name].dataset is dataset]
    registered = {arm for name in names for arm in RUNS[name].experiment.arms}
    unfit = {arm for held, arm in NOT_RUNNABLE if held is dataset}
    paid = {"bko"} if prefix in {"e26-support", "e26-physionet"} else set()
    assert not registered & unfit
    assert registered >= {"real", "bko-draw"}
    assert (registered - {"real", "bko-draw"}) | unfit == FULL_SET | paid
    assert registered <= {"real", *ARMS, *DIRECT_ARMS, *PAID_ARMS, *TOOLS}


def test_the_floor_ablation_runs_in_the_thin_core_runs_alone():
    held = {name for name, run in CONFIRMATORY_RUNS.items() if NOFLOOR in run.experiment.arms}
    thin = [f"{prefix}-core-thin" for prefix in FRAMES]
    assert held == {f"{name}{letter}" for name in thin for letter in ("", *LETTERS)}
    for name in held:
        removal = RUNS[name].experiment.removal
        assert removal is not None
        assert removal.fraction < 1, name


def test_the_not_runnable_arms():
    unfit = {
        dataset: {arm for held, arm in NOT_RUNNABLE if held is dataset}
        for dataset, *_ in FRAMES.values()
    }
    every = {"bko-hier-0", "bko-hier-w", "bko-hier-closed", "bko-direct-2", "bko-kb", "bko-draw-kb"}
    assert unfit == {
        Dataset.SUPPORT2: every,
        Dataset.PHYSIONET2012: every | {"bko-tree"},
        Dataset.NHAMCS: every | {"tabsyn"},
        Dataset.ACS: every | {"bko-logic", "bko-draw-logic", "hb-marginals", "cuts"},
    }
    assert {dataset for dataset, _ in NOT_RUNNABLE} == set(unfit)


def test_the_reasons_of_the_arms_no_plan_refuses():
    assert {pair: why for pair, why in NOT_RUNNABLE.items() if pair[1] not in DIRECT_ARMS} == {
        (Dataset.ACS, "hb-marginals"): (
            "OCCP and POBP each imply more free parameters than the multilevel fit admits"
        ),
        (Dataset.ACS, "cuts"): (
            "every is_a pair joins two codes of the single-valued OCCP, so each implication would "
            "forbid the narrow occupation"
        ),
        (Dataset.NHAMCS, "tabsyn"): (
            "one record alone carries some diagnosis codes, so no selection split leaves every "
            "code in the training rows"
        ),
    }


NO_PAIR: Final = "a conditional draw needs an is_a pair among the drawn concepts, and none joins"
SEVERAL: Final = (
    "some broad concepts each hold more than one narrow concept; one is drawn given a single "
    "narrow concept"
)


def _free(field: str) -> str:
    return f"{field} is a free field, which K gives no value"


def test_the_arms_each_run_leaves_out():
    """A run named here starts by logging each such arm of its own family, slices included."""
    hier_appendix = ("bko-hier-0", "bko-hier-closed")
    component = (
        "a component of 13 concepts, OCCO:11900000 first, is above 12; its assignments are not "
        "enumerated"
    )
    several, none_joins = (dict.fromkeys(hier_appendix, why) for why in (SEVERAL, NO_PAIR))
    tree = "the field rows of dataset physionet2012 hold no tree field of frame physionet2012"
    families = {
        "e26-support-core": {"bko-draw-kb": _free("num.co")},
        "e26-support-appendix": {**several, "bko-kb": _free("num.co")},
        "e26-physionet-core": {"bko-draw-kb": _free("ICUType")},
        "e26-physionet-appendix": {"bko-tree": tree, **none_joins, "bko-kb": _free("ICUType")},
        "e26-nhamcs-core": {"bko-draw-kb": _free("ETOHAB")},
        "e26-nhamcs-appendix": {**several, "bko-kb": _free("ETOHAB")},
        "e27-acs": {"hb-marginals": NOT_RUNNABLE[Dataset.ACS, "hb-marginals"]},
        "e27-acs-core": {"bko-draw-logic": component, "bko-draw-kb": _free("COW")},
        "e27-acs-appendix": {**several, "bko-logic": component, "bko-kb": _free("COW")},
    }
    expected = {
        f"{family}-{fraction}{letter}": arms
        for family, arms in families.items()
        for fraction in ("empty", "thin")
        for letter in ("", *LETTERS)
    }
    assert {name: dict(arms) for name, arms in LEFT_OUT.items()} == expected


OPENING: Final = r"(frame \w+: |\w+:\d+(, \w+:\d+)* )?"
"""What a refusal may open with that its reason leaves out: the frame, or the concepts."""


@pytest.mark.parametrize("dataset", list(REFUSED))
def test_the_not_runnable_direct_arms_are_those_the_plan_refuses(dataset: Dataset):
    """Each reason is the whole refusal after its `OPENING`, `SEVERAL` less what it adds to read
    alone.

    `REFUSED` is held to `_check_draw`'s own refusals by a `--releases` test.
    """
    unfit = {a: why for (d, a), why in NOT_RUNNABLE.items() if d is dataset and a in DIRECT_ARMS}
    assert set(unfit) == set(REFUSED[dataset])
    for arm, reason in unfit.items():
        why = reason
        if reason == SEVERAL:
            why = reason.removeprefix("some broad concepts ")
            why = why.removesuffix(" a single narrow concept")
        assert re.fullmatch(OPENING + re.escape(why), REFUSED[dataset][arm]), arm


@pytest.mark.parametrize("prefix", list(FRAMES))
def test_comparators_at_full_removal_hold_every_tool(prefix: str):
    dataset = FRAMES[prefix][0]
    for tool, (holdouts, _) in TOOLS.items():
        name = f"{prefix}-{tool}"
        assert (name in RUNS) != ((dataset, tool) in NOT_RUNNABLE)
        if name in RUNS:
            experiment = RUNS[name].experiment
            assert tool in experiment.arms
            assert experiment.removal is not None
            assert experiment.removal.fraction == 1
            assert len(experiment.holdout_seeds) == holdouts
    assert EXTRA[f"{prefix}-tabpfn"] == (Model.TABPFN,)


def test_thin_runs_hold_no_out_of_lock_tool():
    thin = {
        name: run.experiment
        for name, run in CONFIRMATORY_RUNS.items()
        if run.experiment.removal is not None and run.experiment.removal.fraction < 1
    }
    assert {name for name in WHOLES if name.endswith("-thin")} == set(thin) & set(WHOLES)
    for name, experiment in thin.items():
        assert not set(experiment.arms) & set(TOOLS), name
        assert not ({name} | wholes_of(name)) & EXTRA.keys(), name


def test_the_confirmatory_classifier_families():
    names = ("e26-support-tabpfn", "e26-physionet-tabpfn", "e26-nhamcs-tabpfn", "e27-acs-tabpfn")
    assert dict(CONFIRMATORY_CLASSIFIERS) == dict.fromkeys(names, Model.TABPFN)
    assert set(names) <= set(EXTRA)


def _fixture_pins(dataset: Dataset) -> list[tuple[Source, bytes]]:
    if dataset is Dataset.PHYSIONET2012:
        return list(built())
    data, stem = {
        Dataset.SUPPORT2: (support2_archive(), "support2"),
        Dataset.NHAMCS: (nhamcs_archive(), "nhamcs-ed-2022"),
        Dataset.ACS: (acs_archive(), "acs-ma-2024"),
    }[dataset]
    return [(pin(data, stem), data)]


@pytest.mark.parametrize("prefix", list(FRAMES))
def test_each_removed_cell_is_a_cell_of_its_frame(prefix: str, tmp_path: Path):
    """`require_cells` over the fixture records' frame, whose cell axes are the dataset's."""
    dataset = FRAMES[prefix][0]
    pins = _fixture_pins(dataset)
    entry = dataclasses.replace(CATALOG[dataset.value], sources=tuple(source for source, _ in pins))
    context = Context(
        open_url=RoutingOpener({source.url: data for source, data in pins}),
        catalog={dataset.value: entry},
    )
    frame = load(dataset, tmp_path, context).frame
    for name in WHOLES:
        if _prefix(name) == prefix:
            require_cells(RUNS[name].experiment, frame)
    absent = dataclasses.replace(
        RUNS[f"{prefix}-empty"].experiment, removal=Removal(("90-99", "male", 1), 1.0)
    )
    with pytest.raises(EvaluationError, match="is not a cell of the"):
        require_cells(absent, frame)


@pytest.mark.parametrize("name", WHOLES)
def test_the_reference_of_each_run(name: str):
    reference = "bko-draw-base" if "-appendix-" in name else "bko-draw"
    assert REFERENCE[name] == reference
    cell = FRAMES[_prefix(name)][1]
    for run in (name, *(f"{name}{letter}" for letter in EXPECTED[name].letters)):
        assert reference_of(run, RUNS[run].experiment, RUNS) == (reference, cell)


CUDA: Final = ("tabsyn", "cuts", "great", "realtabformer")


@pytest.mark.parametrize("name", [name for name in WHOLES if name not in CEILINGS])
def test_the_planned_jobs_of_each_free_family(name: str, tmp_path: Path):
    """A chain per slice, both merges and every reading; GPU slots and fits where a tool runs."""
    letters, entry = EXPECTED[name].letters, name.partition("-")[0]
    jobs = plan([(name, f"{entry}-1")], cpus=4, runs_dir=tmp_path, data_dir=None)
    count = len(letters)
    assert [job.stage for job in jobs] == [
        *(["score", "rows", "panel"] * count),
        *("merge", "panel-merge", *READINGS),
    ]
    scores = [job for job in jobs if job.stage == "score"]
    assert [job.run for job in scores] == [f"{name}{letter}" for letter in letters]
    assert [job.folder for job in scores] == [f"{entry}-{n}" for n in range(1, count + 1)]
    [merged] = [job for job in jobs if job.stage == "merge"]
    assert merged.folder == f"{entry}-{count + 1}"
    tool = name.removeprefix(f"{_prefix(name)}-")
    for job in jobs:
        gpu = (job.stage in {"score", "rows"} and tool in CUDA) or (
            job.stage == "panel" and tool == "tabpfn"
        )
        fits = (job.stage == "score" and tool in TOOLS) or (
            job.stage == "panel" and tool == "tabpfn"
        )
        assert (job.gpu, "--fits" in job.argv) == (int(gpu), fits), job.id


@pytest.mark.parametrize("name", list(CEILINGS))
def test_the_queue_refuses_each_paid_run(name: str, tmp_path: Path):
    with pytest.raises(EvaluationError, match="has the paid arms"):
        plan([(name, "e26-1")], cpus=4, runs_dir=tmp_path, data_dir=None)


type Contrast = tuple[str, str, str]


def _minus(run: str, *against: str) -> tuple[Contrast, ...]:
    """`bko-draw` minus each of `against`, read in `run`."""
    return tuple((run, "bko-draw", arm) for arm in against)


def _tools(prefix: str, *tools: str) -> tuple[Contrast, ...]:
    """`bko-draw` minus each of `tools`, each read in its own run."""
    return tuple((f"{prefix}-{tool}", "bko-draw", tool) for tool in tools)


ALL_TOOLS: Final = ("arf", "forest-diffusion", "tabsyn", "cuts", "great", "realtabformer")
TWELVE: Final = ("none", *CONTROLS_AND_BASELINES)
NO_PAIR_CORE: Final = ("bko-draw-base", "bko-draw-nomap", "bko-draw-logic")
THIN_CORE: Final = (*CORE, NOFLOOR)
NO_PAIR_THIN_CORE: Final = (
    *("bko-draw-base", "bko-draw-nocoherent", "bko-draw-nomap", "bko-draw-logic"),
    NOFLOOR,
)
ACS_THIN_CORE: Final = ("bko-draw-base", "bko-draw-nocoherent", "bko-draw-nomap", NOFLOOR)

FAMILIES: Final = {
    "comparators-empty": (
        53,
        (
            *_minus("e26-support-empty", *TWELVE),
            *_tools("e26-support", *ALL_TOOLS),
            *_minus("e26-physionet-empty", *TWELVE),
            *_tools("e26-physionet", *ALL_TOOLS),
            *_minus("e26-nhamcs-empty", *TWELVE),
            *_tools("e26-nhamcs", "arf", "forest-diffusion", "cuts", "great", "realtabformer"),
        ),
    ),
    "comparators-thin": (
        36,
        (
            *_minus("e26-support-thin", *TWELVE),
            *_minus("e26-physionet-thin", *TWELVE),
            *_minus("e26-nhamcs-thin", *TWELVE),
        ),
    ),
    "tabpfn": (
        3,
        (
            *_minus("e26-support-tabpfn", "none"),
            *_minus("e26-physionet-tabpfn", "none"),
            *_minus("e26-nhamcs-tabpfn", "none"),
        ),
    ),
    "core-support-empty": (5, _minus("e26-support-core-empty", *CORE)),
    "core-support-thin": (6, _minus("e26-support-core-thin", *THIN_CORE)),
    "core-physionet-empty": (3, _minus("e26-physionet-core-empty", *NO_PAIR_CORE)),
    "core-physionet-thin": (5, _minus("e26-physionet-core-thin", *NO_PAIR_THIN_CORE)),
    "core-nhamcs-empty": (5, _minus("e26-nhamcs-core-empty", *CORE)),
    "core-nhamcs-thin": (6, _minus("e26-nhamcs-core-thin", *THIN_CORE)),
    "paid-empty": (
        2,
        (*_minus("e26-support-bko-empty", "bko"), *_minus("e26-physionet-bko-empty", "bko")),
    ),
    "paid-thin": (
        2,
        (*_minus("e26-support-bko-thin", "bko"), *_minus("e26-physionet-bko-thin", "bko")),
    ),
    "acs-empty": (
        16,
        (
            *_minus("e27-acs-empty", "none", *ACS_CONTROLS_AND_BASELINES),
            *_tools("e27-acs", "arf", "forest-diffusion", "tabsyn", "great", "realtabformer"),
        ),
    ),
    "acs-thin": (11, _minus("e27-acs-thin", "none", *ACS_CONTROLS_AND_BASELINES)),
    "acs-core-empty": (2, _minus("e27-acs-core-empty", "bko-draw-base", "bko-draw-nomap")),
    "acs-core-thin": (4, _minus("e27-acs-core-thin", *ACS_THIN_CORE)),
}
"""Each Holm family's registered size and contrasts."""


def test_holm_families():
    assert dict(HOLM) == {family: contrasts for family, (_, contrasts) in FAMILIES.items()}
    assert {family: len(held) for family, held in HOLM.items()} == {
        family: size for family, (size, _) in FAMILIES.items()
    }


def test_each_holm_contrast_is_read_in_its_run_and_in_one_family():
    every = [contrast for held in HOLM.values() for contrast in held]
    assert len(set(every)) == len(every)
    appendix = {arm for arms in APPENDIX.values() for arm in arms}
    for run, arm, against in every:
        assert run in WHOLES
        assert {arm, against} <= set(RUNS[run].experiment.arms), (run, against)
        assert against not in {"real", *appendix}, (run, against)


@pytest.mark.parametrize("prefix", list(FRAMES))
def test_the_holm_families_leave_out_the_contrasts_the_draw_fixes_and_no_other(prefix: str):
    """On a frame with no `is_a` pair kept, `bko-draw` draws `bko-draw-nohier`'s bytes, and at 1.0
    `bko-draw-nocoherent` draws `bko-draw-base`'s; at the thin fraction the floor parts those two.

    `PLANS` is held to each frame's plan by a `--releases` test.
    """
    pair = {"bko-draw-nohier", "bko-draw-nocoherent"}
    kept = bool(PLANS[FRAMES[prefix][0]].kept)
    expected = {
        "empty": pair if kept else set(),
        "thin": pair if kept else {"bko-draw-nocoherent"},
    }
    for fraction, left in expected.items():
        run = f"{prefix}-core-{fraction}"
        held = {against for each in HOLM.values() for name, _, against in each if name == run}
        assert held & pair == left
        assert (NOFLOOR in held) == (fraction == "thin")


FAMILY_ROWS: Final = {
    "Comparators, health, 1.0": (("comparators-empty",),),
    "Comparators, health, thin": (("comparators-thin",),),
    "TabPFN, health, 1.0": (("tabpfn",),),
    "Core ablations, per dataset, 1.0": (
        ("core-support-empty",),
        ("core-nhamcs-empty",),
        ("core-physionet-empty",),
    ),
    "Core ablations, per dataset, thin": (
        ("core-support-thin",),
        ("core-nhamcs-thin",),
        ("core-physionet-thin",),
    ),
    "Paid, one family per fraction": (("paid-empty", "paid-thin"),),
    "ACS, 1.0": (("acs-empty",),),
    "ACS, thin": (("acs-thin",),),
    "ACS core ablations, 1.0": (("acs-core-empty",),),
    "ACS core ablations, thin": (("acs-core-thin",),),
    "Outside every family": (),
}
"""Each row of `docs/RESEARCH.md`'s table of families, by label: for each size its Size cell gives,
in order, the `HOLM` families of that size."""


def _family_sizes() -> dict[str, str]:
    """Each row's Size cell by its Family label, the table found by its header row."""
    lines = (REPO_ROOT / "docs" / "RESEARCH.md").read_text(encoding="utf-8").splitlines()
    [header] = [
        at for at, line in enumerate(lines) if line == "| Family | Contrasts | Size | Correction |"
    ]
    rows = itertools.takewhile(lambda line: line.startswith("|"), lines[header + 2 :])
    cells = [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]
    sizes = {family: size for family, _, size, _ in cells}
    assert len(sizes) == len(cells)
    return sizes


def test_the_registrations_table_gives_each_family_its_size():
    sizes = {
        label: ", ".join(
            "/".join(sorted({str(len(HOLM[family])) for family in families})) for families in row
        )
        or "none"
        for label, row in FAMILY_ROWS.items()
    }
    assert _family_sizes() == sizes
    assert sorted(f for row in FAMILY_ROWS.values() for held in row for f in held) == sorted(HOLM)
