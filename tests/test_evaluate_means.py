"""`python -m bko.evaluate means`: each arm's mean of any measure, scope and source of its scores.

`bko.evaluate.means` holds the reading; `docs/DEVELOPMENT.md` (Evaluation) holds its contract.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import logging
import math

import pandas as pd
import pytest

from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.experiment import Experiment
from bko.evaluate.means import MEANS_COLUMNS, Mean, means
from bko.evaluate.scores import Measure, Scope, Score, Source, render
from tests.test_evaluate_compare import UNJUDGED


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

THREE = dataclasses.replace(UNJUDGED, holdout_seeds=(0, 1, 2))
"""A run of the arms `none`, `class-weight` and `smote` that judges no criterion, on three
holdouts."""

NO_NONE = dataclasses.replace(THREE, arms=("class-weight", "smote"), comparators=("class-weight",))
"""`THREE` without the arm `none`, as E18's runs are."""


def series(
    values: dict[str, list[float]],
    *,
    measure: Measure = Measure.RECALL,
    scope: Scope = Scope.ALL,
    source: Source = Source.AUGMENTED,
) -> list[Score]:
    """Each arm's scores by holdout 0, 1, ..."""
    return [
        Score(h, arm, source, measure, scope, value)
        for arm, by_holdout in values.items()
        for h, value in enumerate(by_holdout)
    ]


def run(
    tmp_path, caplog, rows: list[Score], *extra: str, experiment: Experiment = THREE
) -> tuple[int, str, list[str]]:
    """`means`' exit code, stdout and log lines over `rows` written as the run `e1`'s scores."""
    path = tmp_path / "scores.csv"
    path.write_text(render(rows), encoding="utf-8")
    out = io.StringIO()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        code = main(
            ["means", "e1", str(path), *extra], context=Context(experiment=experiment), out=out
        )
    return code, out.getvalue(), [record.getMessage() for record in caplog.records]


def frame(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[""])


def test_a_mean_matches_a_hand_computed_literal(tmp_path, caplog):
    # smote: mean (0.5 + 0.7 + 0.9) / 3 = 0.7, sd sqrt((0.04 + 0 + 0.04) / 2) = 0.2.
    # none: mean (0.1 + 0.2 + 0.6) / 3 = 0.3, sd sqrt((0.04 + 0.01 + 0.09) / 2) = sqrt(0.07).
    rows = [
        *series({"smote": [0.5, 0.7, 0.9], "none": [0.1, 0.2, 0.6]}),
        *series({"smote": [0.4, 0.4, 0.4]}, scope=Scope.FLAGGED),
    ]
    found = means(rows, measures=[Measure.RECALL], scopes=[Scope.ALL], sources=[Source.AUGMENTED])
    assert [(f.arm, f.holdouts, f.undefined) for f in found] == [("smote", 3, 0), ("none", 3, 0)]
    assert found[0].mean == pytest.approx(0.7)
    assert found[0].sd == pytest.approx(0.2)
    code, out, lines = run(
        tmp_path,
        caplog,
        rows,
        "--measure",
        "recall",
        "--scope",
        "all",
        "--scope",
        "flagged-subgroups",
    )
    assert code == 0
    table = frame(out)
    assert tuple(table.columns) == MEANS_COLUMNS
    assert table[["arm", "scope"]].values.tolist() == [
        ["none", "all"],
        ["smote", "all"],
        ["smote", "flagged-subgroups"],
    ]
    assert table["mean"].tolist() == pytest.approx([0.3, 0.7, 0.4])
    assert table["sd"].tolist() == pytest.approx([math.sqrt(0.07), 0.2, 0.0])
    assert (
        "mean arm=none source=augmented measure=recall scope=all holdouts=3 undefined=0 "
        "mean=0.300000 sd=0.264575"
    ) in lines


def test_an_undefined_holdout_is_left_out_and_counted(tmp_path, caplog):
    # smote: mean (0.5 + 0.9) / 2 = 0.7, sd sqrt((0.04 + 0.04) / 1) = sqrt(0.08).
    rows = series({"smote": [0.5, math.nan, 0.9], "none": [math.nan, math.nan, 0.2]})
    found = means(rows, measures=[Measure.RECALL], scopes=[Scope.ALL], sources=[Source.AUGMENTED])
    smote, none = found
    assert smote == Mean("smote", "augmented", "recall", "all", 2, 1, smote.mean, smote.sd)
    assert smote.mean == pytest.approx(0.7)
    assert smote.sd == pytest.approx(math.sqrt(0.08))
    assert (none.holdouts, none.undefined, none.mean) == (1, 2, pytest.approx(0.2))
    assert math.isnan(none.sd)
    code, out, _ = run(tmp_path, caplog, rows, "--measure", "recall", "--scope", "all")
    assert code == 0
    table = frame(out)
    assert table["undefined"].tolist() == [2, 1]
    assert math.isnan(table["sd"].iloc[0])


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (series({"smote": [0.5, 0.7]}), "holdouts are not the run's"),
        (series({"smote": [0.5, 0.7, 0.9, 0.1]}), "holdouts are not the run's"),
        (series({"bko": [0.5, 0.7, 0.9]}), "not arms of the run"),
    ],
)
def test_scores_of_another_run_are_refused(tmp_path, caplog, rows, message):
    code, out, lines = run(tmp_path, caplog, rows, "--measure", "recall", "--scope", "all")
    assert code == 2
    assert out == ""
    assert any(message in line for line in lines)


HELD_OUT_ROWS = series(
    {"none": [0.25, 0.25, 0.25]}, measure=Measure.HELD_OUT_RATIO, source=Source.HELD_OUT
)
"""The held-out rows every `score` run writes under the arm `none`, an arm of the run or not."""


def test_held_out_rows_are_set_aside_in_a_run_without_the_arm_none(tmp_path, caplog):
    rows = [*series({"smote": [0.5, 0.7, 0.9]}), *HELD_OUT_ROWS]
    code, out, _ = run(
        tmp_path, caplog, rows, "--measure", "recall", "--scope", "all", experiment=NO_NONE
    )
    assert code == 0
    assert frame(out)["arm"].tolist() == ["smote"]


def test_held_out_rows_are_read_last_in_a_run_without_the_arm_none(tmp_path, caplog):
    rows = [
        *HELD_OUT_ROWS,
        *series({"smote": [0.5, 0.7, 0.9]}, measure=Measure.HELD_OUT_RATIO, source=Source.HELD_OUT),
    ]
    code, out, _ = run(
        tmp_path,
        caplog,
        rows,
        *("--measure", "held-out-ratio", "--scope", "all", "--source", "held-out"),
        experiment=NO_NONE,
    )
    assert code == 0
    table = frame(out)
    assert table["arm"].tolist() == ["smote", "none"]
    assert table["mean"].tolist() == [pytest.approx(0.7), pytest.approx(0.25)]


@pytest.mark.parametrize(
    ("rows", "stray"),
    [
        (series({"smote": [0.5, 0.7, 0.9], "none": [0.1, 0.2, 0.6]}), "['none']"),
        (
            [
                *series({"smote": [0.5, 0.7, 0.9]}),
                *series(
                    {"bko": [0.25, 0.25, 0.25]},
                    measure=Measure.HELD_OUT_RATIO,
                    source=Source.HELD_OUT,
                ),
            ],
            "['bko']",
        ),
    ],
)
def test_rows_outside_the_held_out_rows_still_name_the_runs_arms(tmp_path, caplog, rows, stray):
    code, out, lines = run(
        tmp_path, caplog, rows, "--measure", "recall", "--scope", "all", experiment=NO_NONE
    )
    assert (code, out) == (2, "")
    assert any(f"the scores name {stray}, which are not arms of the run" in line for line in lines)


def test_a_measure_no_row_holds_is_refused(tmp_path, caplog):
    rows = series({"smote": [0.5, 0.7, 0.9]})
    code, out, lines = run(
        tmp_path, caplog, rows, "--measure", "recall", "--measure", "precision", "--scope", "all"
    )
    assert code == 2
    assert out == ""
    assert any("measure=precision scope=all" in line and "no row" in line for line in lines)


def test_the_csv_and_the_closing_line_agree(tmp_path, caplog):
    rows = [
        *series({"none": [0.1, 0.2, 0.6], "smote": [0.5, 0.7, 0.9]}),
        *series({"smote": [0.6, 0.6, 0.7]}, source=Source.REPLICA),
    ]
    code, out, lines = run(
        tmp_path,
        caplog,
        rows,
        "--measure",
        "recall",
        "--scope",
        "all",
        "--source",
        "augmented",
        "--source",
        "replica",
    )
    assert code == 0
    raw = (tmp_path / "scores.csv").read_bytes()
    assert lines[0].startswith("versions commit=")
    assert f"means scores={tmp_path / 'scores.csv'} sha256={hashlib.sha256(raw).hexdigest()}" in (
        lines
    )
    assert lines[-1] == f"means rows=3 sha256={hashlib.sha256(out.encode()).hexdigest()}"
    assert frame(out)["source"].tolist() == ["augmented", "augmented", "replica"]


def test_an_absent_or_non_finite_holdout_is_undefined(tmp_path, caplog):
    rows = [
        *series({"smote": [0.5, 0.7, 0.9]}),
        Score(0, "none", Source.AUGMENTED, Measure.RECALL, Scope.ALL, 0.2),
        Score(2, "none", Source.AUGMENTED, Measure.RECALL, Scope.ALL, 0.4),
        *series({"class-weight": [0.1, math.inf, 0.3]}),
    ]
    found = means(rows, measures=[Measure.RECALL], scopes=[Scope.ALL], sources=[Source.AUGMENTED])
    by_arm = {f.arm: f for f in found}
    assert (by_arm["none"].holdouts, by_arm["none"].undefined) == (2, 1)
    assert by_arm["none"].mean == pytest.approx(0.3)
    assert (by_arm["class-weight"].holdouts, by_arm["class-weight"].undefined) == (2, 1)
    assert by_arm["class-weight"].mean == pytest.approx(0.2)
    assert math.isfinite(by_arm["class-weight"].sd)


def test_a_source_no_row_holds_is_refused(tmp_path, caplog):
    rows = series({"smote": [0.5, 0.7, 0.9]})
    code, out, lines = run(
        tmp_path, caplog, rows, "--measure", "recall", "--scope", "all", "--source", "replica"
    )
    assert code == 2
    assert out == ""
    assert any("source=replica" in line and "no row" in line for line in lines)


@pytest.mark.parametrize(
    ("flag", "value"), [("--measure", "recall"), ("--scope", "all"), ("--source", "augmented")]
)
def test_a_repeated_value_is_refused_and_named(tmp_path, caplog, flag, value):
    rows = series({"smote": [0.5, 0.7, 0.9]})
    base = {"--measure": "recall", "--scope": "all"}
    args = [token for k, v in base.items() for token in (k, v)]
    code, out, lines = run(tmp_path, caplog, rows, *args, flag, value, flag, value)
    assert code == 2
    assert out == ""
    assert any(f"{flag} {value} is given twice" in line for line in lines)


def test_the_default_source_is_augmented_only(tmp_path, caplog):
    rows = [
        *series({"smote": [0.5, 0.7, 0.9]}),
        *series({"smote": [0.6, 0.6, 0.7]}, source=Source.REPLICA),
    ]
    code, out, _ = run(tmp_path, caplog, rows, "--measure", "recall", "--scope", "all")
    assert code == 0
    assert frame(out)["source"].tolist() == ["augmented"]


def test_a_scope_no_row_holds_is_refused(tmp_path, caplog):
    rows = series({"smote": [0.5, 0.7, 0.9]})
    code, out, lines = run(
        tmp_path, caplog, rows, "--measure", "recall", "--scope", "flagged-subgroups"
    )
    assert code == 2
    assert out == ""
    assert any("scope=flagged-subgroups" in line and "no row" in line for line in lines)


def test_a_pair_held_only_under_another_source_is_refused(tmp_path, caplog):
    rows = [
        *series({"smote": [0.5, 0.7, 0.9]}),
        *series({"smote": [0.6, 0.6, 0.7]}, measure=Measure.PRECISION, source=Source.REPLICA),
    ]
    code, out, lines = run(tmp_path, caplog, rows, "--measure", "precision", "--scope", "all")
    assert code == 2
    assert out == ""
    assert any("measure=precision scope=all" in line and "no row" in line for line in lines)


def test_an_arm_with_every_holdout_undefined_writes_blanks(tmp_path, caplog):
    rows = [
        *series({"smote": [0.5, 0.7, 0.9], "none": [math.nan, math.nan, math.nan]}),
    ]
    code, out, lines = run(tmp_path, caplog, rows, "--measure", "recall", "--scope", "all")
    assert code == 0
    table = frame(out)
    none = table[table["arm"] == "none"].iloc[0]
    assert (none["holdouts"], none["undefined"]) == (0, 3)
    assert math.isnan(none["mean"])
    assert math.isnan(none["sd"])
    assert "none,augmented,recall,all,0,3,," in out
    assert (
        "mean arm=none source=augmented measure=recall scope=all holdouts=0 undefined=3 "
        "mean=nan sd=nan"
    ) in lines


def test_two_measures_come_in_the_order_given(tmp_path, caplog):
    rows = [
        *series({"none": [0.1, 0.2, 0.6], "smote": [0.5, 0.7, 0.9]}),
        *series({"none": [0.3, 0.3, 0.3], "smote": [0.4, 0.4, 0.4]}, measure=Measure.PRECISION),
        *series({"smote": [0.6, 0.6, 0.7]}, source=Source.REPLICA),
    ]
    code, out, _ = run(
        tmp_path,
        caplog,
        rows,
        "--measure",
        "precision",
        "--measure",
        "recall",
        "--scope",
        "all",
        "--source",
        "replica",
        "--source",
        "augmented",
    )
    assert code == 0
    assert frame(out)[["arm", "source", "measure"]].values.tolist() == [
        ["none", "augmented", "precision"],
        ["none", "augmented", "recall"],
        ["smote", "replica", "recall"],
        ["smote", "augmented", "precision"],
        ["smote", "augmented", "recall"],
    ]


def test_a_missing_scores_path_exits_two(tmp_path, caplog):
    out = io.StringIO()
    code = main(
        ["means", "e1", str(tmp_path / "absent.csv"), "--measure", "recall", "--scope", "all"],
        context=Context(experiment=THREE),
        out=out,
    )
    assert code == 2
    assert out.getvalue() == ""
