"""A one-label training set, as a short fill at a synthetic share of 1 leaves: the arm scores blank.

The arm's `AUGMENTED` measures are NaN under the keys a fit writes, its `ADDED` rows stay, and
the run goes on; an empty training set still stops it. `build` runs a both-labels share run whose
CSV and masked log `tests/golden/share/` pins. When a deliberate change moves those bytes, and only
then, regenerate both files from the repository root and review their diff:

uv run --no-sync python -c '
import tempfile; from pathlib import Path
from tests.test_evaluate_share_undefined import GOLDEN, build
text, log = build(Path(tempfile.mkdtemp()))
(GOLDEN / "scores.csv").write_text(text, encoding="utf-8")
(GOLDEN / "log.txt").write_text(log, encoding="utf-8")' </dev/null
"""

from __future__ import annotations

import dataclasses
import io
import logging
import math
import re
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, number, unit_weights
from bko.baselines.request import Request
from bko.evaluate.__main__ import main
from bko.evaluate.classifier import Factory, Model, build_hgb
from bko.evaluate.classifier import build as build_lr
from bko.evaluate.context import Context
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM, REAL_ARM
from bko.evaluate.filling import Logged
from bko.evaluate.run import run, score_holdout
from bko.evaluate.run_scores import _arm_scores
from bko.evaluate.scores import Measure, Scope, Score, Source, parse, render
from tests._evaluate_bko_fixtures import NARROW
from tests._evaluate_fixtures import FAST_ARMS
from tests._frame_fixtures import TOY, TOY_PARTS, toy_records
from tests._log_masks import masked
from tests.test_evaluate_direct import g2_context
from tests.test_evaluate_panel import folder_and_store, paneled
from tests.test_evaluate_share import FULL, SCORED


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


GOLDEN: Final = Path(__file__).parent / "golden" / "share"

CELL: Final = ("<55", "female", 1)
"""`VARIED`'s young women with the condition."""

ONE: Final = dataclasses.replace(
    NARROW,
    holdout_seeds=(0, 1),
    arms=(REAL_ARM, "smote", "label-bootstrap"),
    candidate="label-bootstrap",
    comparators=("smote",),
    criteria=(),
    decontaminate=False,
    flagged_cell=CELL,
    synthetic_share=Fraction(1),
)
"""Every training row replaced: SMOTE and the label bootstrap beside `real`."""


class _Kept(logging.Handler):
    """Keeps every record's message."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def build(root: Path) -> tuple[str, str]:
    """`ONE`'s `score` under `root` with both labels in every fill: its CSV and masked log.

    `root` is resolved first, so a fetched path reads `<root>` whichever spelling it was given in.
    """
    ctx, _ = g2_context()
    arms = {name: FAST_ARMS[name] for name in ("smote", "label-bootstrap")}
    ctx = dataclasses.replace(ctx, experiment=ONE, arms=arms)
    return _scored(root.resolve(), ctx)


def _scored(root: Path, ctx: Context) -> tuple[str, str]:
    """`ctx`'s `score` with its data under `root`: its CSV and its messages masked."""
    kept, logger = _Kept(), logging.getLogger()
    level = logger.level
    logger.addHandler(kept)
    logger.setLevel(logging.INFO)
    try:
        out = io.StringIO()
        assert main(["score", "--data-dir", str(root / "data")], context=ctx, out=out) == 0
    finally:
        logger.removeHandler(kept)
        logger.setLevel(level)
    return out.getvalue(), "\n".join(masked(kept.messages, root))


ALL: Final = dataclasses.replace(SCORED, synthetic_share=Fraction(1))
"""The toy share run at share 1: each arm's training set is its fill alone."""

LR: Final[Mapping[Model, Factory]] = {Model.LR: build_lr}
BOTH: Final[Mapping[Model, Factory]] = {Model.LR: build_lr, Model.HGB: build_hgb}
HGB_FIRST: Final[Mapping[Model, Factory]] = {Model.HGB: build_hgb, Model.LR: build_lr}
"""`BOTH` in the other order: a fit still writes LR's keys first."""

UNDEFINED: Final = re.compile(
    r"undefined training holdout=(\d+) arm=smote rows=(\d+) labels=1 held=1"
)


def thin(labels: tuple[int, ...], label: str) -> Runner:
    """SMOTE's fill less every row whose `label` column is outside `labels`."""
    full = FAST_ARMS["smote"]

    def thinned(train: pd.DataFrame, request: Request) -> Baseline:
        filled = full(train, request)
        added = filled.added
        return Baseline(number(added.loc[added[label].isin(labels)]), filled.weights, {})

    return thinned


def _toy_arms(labels: tuple[int, ...]) -> dict[str, Runner]:
    return {"smote": thin(labels, TOY.label), "label-bootstrap": FAST_ARMS["label-bootstrap"]}


def _holdout(labels: tuple[int, ...], logged: Logged | None = None) -> list[Score]:
    """Holdout 0 of `ALL` on the toy split, SMOTE's fill holding only `labels`."""
    return score_holdout(
        TOY_PARTS,
        ALL,
        _toy_arms(labels),
        models=LR,
        frame=TOY,
        logged=logged,
        rows=(),
        source_name="",
    )


def _direct(
    labels: tuple[int, ...],
    *,
    missing: int = 0,
    models: Mapping[Model, Factory] = LR,
    calibration: bool = False,
    roc: bool = False,
    name: str = "smote",
    blank: list[str] | None = None,
) -> list[Score]:
    """`_arm_scores` of an arm whose training set is the toy training rows holding `labels`.

    `missing` label-0 rows follow with their label blanked.
    """
    train = TOY_PARTS.train
    rows = train.loc[train[TOY.label].isin(labels), list(TOY.columns)]
    if missing:
        blanked = train.loc[train[TOY.label] == 0, list(TOY.columns)].head(missing)
        rows = pd.concat([rows, blanked.assign(**{TOY.label: math.nan})])
    baseline = Baseline(number(rows), unit_weights(train), {})
    return _arm_scores(
        0,
        name,
        baseline,
        TOY_PARTS,
        TOY_PARTS.test,
        (FULL,),
        models,
        TOY,
        0.5,
        calibration,
        kept=train.iloc[:0],
        roc=roc,
        blank=blank,
    )


def _keys(scores: list[Score]) -> list[tuple[Source, Measure, Scope]]:
    return [(s.source, s.measure, s.scope) for s in scores]


def test_a_one_label_training_set_completes_and_blanks_the_arm():
    logged = Logged()
    scores = _holdout((1,), logged)
    augmented = [s for s in scores if s.arm == "smote" and s.source is Source.AUGMENTED]
    assert augmented
    assert all(math.isnan(s.value) for s in augmented)
    assert logged.blank == ["smote"]
    other = [s for s in scores if s.arm == "label-bootstrap" and s.source is Source.AUGMENTED]
    assert not all(math.isnan(s.value) for s in other)


def test_an_empty_training_set_still_raises():
    blank: list[str] = []
    with pytest.raises(
        EvaluationError,
        match=r"holdout 0 arm smote trains on 0 rows of 0 labels; a classifier needs both$",
    ):
        _direct((), blank=blank)
    assert blank == []


@pytest.mark.parametrize("roc", [False, True])
@pytest.mark.parametrize("calibration", [False, True])
@pytest.mark.parametrize("models", [LR, BOTH, HGB_FIRST], ids=["lr", "lr-hgb", "hgb-lr"])
def test_the_blank_holdout_holds_a_fitted_holdouts_keys_in_order(models, calibration, roc):
    blank: list[str] = []
    undefined = _direct((1,), models=models, calibration=calibration, roc=roc, blank=blank)
    fitted = _direct((0, 1), models=models, calibration=calibration, roc=roc)
    assert _keys(undefined) == _keys(fitted)
    augmented = [s.value for s in undefined if s.source is Source.AUGMENTED]
    assert augmented
    assert all(math.isnan(value) for value in augmented)
    assert blank == ["smote"]


def test_the_warning_counts_the_training_rows(caplog):
    caplog.set_level(logging.WARNING, logger="bko.evaluate")
    _direct((1,))
    train = TOY_PARTS.train
    expected = int((train[TOY.label] == 1).sum())
    found = [m for r in caplog.records if (m := UNDEFINED.fullmatch(r.getMessage()))]
    assert [int(m[2]) for m in found] == [expected]


def test_a_missing_label_is_not_a_second_label(caplog):
    caplog.set_level(logging.WARNING, logger="bko.evaluate")
    blank: list[str] = []
    scores = _direct((1,), missing=3, blank=blank)
    assert blank == ["smote"]
    assert all(math.isnan(s.value) for s in scores if s.source is Source.AUGMENTED)
    rows = int((TOY_PARTS.train[TOY.label] == 1).sum()) + 3
    # The blanked labels make the column float, so the held label reads `1.0`.
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [f"undefined training holdout=0 arm=smote rows={rows} labels=1 held=1.0"]


def test_added_rows_are_still_written_for_the_blank_arm():
    undefined = [s for s in _holdout((1,)) if s.arm == "smote" and s.source is Source.ADDED]
    fitted = [s for s in _holdout((0, 1)) if s.arm == "smote" and s.source is Source.ADDED]
    assert _keys(undefined) == _keys(fitted)
    rows = {s.measure: s.value for s in undefined}
    assert 0 < rows[Measure.ROWS] < {s.measure: s.value for s in fitted}[Measure.ROWS]
    assert not math.isnan(rows[Measure.DCR_MEDIAN])


def test_the_other_arms_are_unchanged():
    def others(scores: list[Score]) -> str:
        return render(s for s in scores if s.arm != "smote")

    assert others(_holdout((1,))) == others(_holdout((0, 1)))


def test_both_warnings_are_logged_and_the_tally_counts_fits_not_nan(caplog):
    # The held records hold no positive, so every fitted arm's AUC-PR is NaN in every scope;
    # the tally counts SMOTE's unfitted holdouts alone.
    records = toy_records()
    held = frozenset(int(i) for i in records.index[records[TOY.label] == 0][::5])
    caplog.set_level(logging.INFO, logger="bko.evaluate")
    scores = run(
        records,
        ALL,
        _toy_arms((1,)),
        models=LR,
        frame=TOY,
        held=held,
        rows=(),
        source_name="",
    )
    fitted = [
        s.value
        for s in scores
        if s.arm == "label-bootstrap"
        and s.source is Source.AUGMENTED
        and s.measure is Measure.AUC_PR
    ]
    assert fitted
    assert all(math.isnan(value) for value in fitted)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    found = [match[1] for m in warnings if (match := UNDEFINED.fullmatch(m))]
    assert found == ["0", "1"]
    tallies = [m for m in warnings if m.startswith("undefined trainings ")]
    assert tallies == ["undefined trainings arm=smote holdouts=2 of=2"]
    assert not [m for m in warnings if m.startswith("undefined replicas ")]


def test_the_tally_counts_one_blank_holdout_of_two(caplog):
    calls = iter(range(len(ALL.holdout_seeds)))
    thinned, full = thin((1,), TOY.label), FAST_ARMS["smote"]

    def first_only(train: pd.DataFrame, request: Request) -> Baseline:
        return (thinned if next(calls) == 0 else full)(train, request)

    caplog.set_level(logging.INFO, logger="bko.evaluate")
    run(
        toy_records(),
        ALL,
        {"smote": first_only, "label-bootstrap": FAST_ARMS["label-bootstrap"]},
        models=LR,
        frame=TOY,
        rows=(),
        source_name="",
    )
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert [match[1] for m in warnings if (match := UNDEFINED.fullmatch(m))] == ["0"]
    tallies = [m for m in warnings if m.startswith("undefined trainings ")]
    assert tallies == ["undefined trainings arm=smote holdouts=1 of=2"]


def test_rows_and_panel_rescore_blank_too(tmp_path, caplog):
    arms = {"smote": thin((1,), "target"), "label-bootstrap": FAST_ARMS["label-bootstrap"]}
    kept, root = _Kept(), logging.getLogger()
    root.addHandler(kept)
    try:
        folder, store = folder_and_store(tmp_path, caplog, ONE, arms)
        code, text = paneled(tmp_path, folder, store, experiment=ONE, arms=arms)
    finally:
        root.removeHandler(kept)
    assert code == 0
    blank = [s for s in parse(text) if s.arm == "smote" and s.source is Source.AUGMENTED]
    assert {s.measure.value.removeprefix("recall") for s in blank if s.scope is Scope.ALL} >= {
        "",
        "-hgb",
        "-rf",
    }
    assert all(math.isnan(s.value) for s in blank)
    # `score`, then `rows`, then `panel`: each warns per holdout and tallies once.
    found = [m for m in kept.messages if UNDEFINED.fullmatch(m)]
    assert len(found) == 3 * len(ONE.holdout_seeds)
    tallies = [m for m in kept.messages if m.startswith("undefined trainings ")]
    assert tallies == ["undefined trainings arm=smote holdouts=2 of=2"] * 3


def test_prior_shift_with_one_label_raises():
    blank: list[str] = []
    message = (
        rf"holdout 0 arm {PRIOR_SHIFT_ARM} trains on \d+ rows of 1 labels;"
        r" prior-shift's offsets need both labels$"
    )
    with pytest.raises(EvaluationError, match=message):
        _direct((1,), name=PRIOR_SHIFT_ARM, blank=blank)
    assert blank == []


def test_a_run_with_both_labels_is_byte_equal(tmp_path):
    text, log = build(tmp_path)
    assert text == (GOLDEN / "scores.csv").read_text(encoding="utf-8")
    assert log == (GOLDEN / "log.txt").read_text(encoding="utf-8")
