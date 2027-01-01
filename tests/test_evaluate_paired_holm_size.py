"""`paired --holm-size`: Holm over a family whose absent contrasts sit at p = 1.

ADR `research/paired-contrast-reading` records the reading; `bko.evaluate.holm` holds it.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest

from bko.evaluate.errors import EvaluationError
from bko.evaluate.holm import holm, sized_holm
from bko.evaluate.scores import Measure
from tests.test_evaluate_compare import write
from tests.test_evaluate_paired import (
    FOUR,
    frame,
    held,
    invocation,
    paired_lines,
    run,
    series,
    two_pairs,
)
from tests.test_evaluate_paired_across import OURS, THEIRS, scores_file
from tests.test_evaluate_paired_across import across as across_argv
from tests.test_evaluate_paired_across import run as run_across


CLASS_WEIGHT = "smote:class-weight"

APART: dict[str, list[float | None]] = {
    "smote": [0.9, 0.91, 0.93, 0.95],
    "none": [0.4, 0.42, 0.4, 0.43],
    "class-weight": [0.6, 0.5, 0.62, 0.6],
}
"""Each arm's recall by holdout: contrasts far enough apart that no adjusted p reaches the cap."""


def apart(tmp_path: Path, **changed: list[float | None]) -> Path:
    """`APART`'s scores, and the same in AUC-PR, with the arms `changed` names replaced."""
    values = {**APART, **{arm.replace("_", "-"): given for arm, given in changed.items()}}
    rows = [*held(FOUR.holdout_seeds), *series(values), *series(values, measure=Measure.AUC_PR)]
    return write(tmp_path, "scores.csv", rows)


def test_holm_size_counts_absent_contrasts_at_one():
    assert holm([0.01, 0.04], size=4) == pytest.approx([0.04, 0.12])


@pytest.mark.parametrize(
    "ps", [[0.01, 0.04], [0.03, 0.01, 0.2], [0.001, 0.02, 0.021, 0.5], [0.3], []]
)
def test_holm_size_equals_padding_with_ones(ps: list[float]):
    assert holm(ps, size=len(ps) + 2) == holm([*ps, 1.0, 1.0])[: len(ps)]


def test_holm_size_below_the_defined_count_is_refused():
    with pytest.raises(ValueError, match="holm size 2 is below the 3 defined p values"):
        holm([0.01, 0.04, 0.03], size=2)


def test_holm_size_counts_no_nan_as_defined():
    found = holm([0.01, math.nan, 0.04], size=2)
    assert found[0] == pytest.approx(0.02)
    assert math.isnan(found[1])
    assert found[2] == pytest.approx(0.04)


def test_the_log_line_counts_no_nan_as_defined(caplog):
    with caplog.at_level(logging.INFO):
        sized_holm([0.01, math.nan, 0.04], size=3)
    assert caplog.messages == ["paired holm-size size=3 defined=2"]


def test_the_log_line_without_a_size_gives_the_defined_count(caplog):
    with caplog.at_level(logging.INFO):
        sized_holm([0.01, math.nan, 0.04], size=None)
    assert caplog.messages == ["paired holm-size size=2 defined=2"]


def test_holm_without_size_is_unchanged():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.6]) == [1.0, 1.0]
    assert holm([]) == []
    assert holm([0.001, 0.02, 0.021, 0.5]) == pytest.approx([0.004, 0.06, 0.06, 0.5])
    assert holm([0.01, 0.04, 0.03], size=3) == holm([0.01, 0.04, 0.03])


def test_paired_holm_size_option(tmp_path, caplog):
    """The second pass of a family of 5 whose other three contrasts never ran."""
    path = apart(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    assert caplog.messages.count("paired holm-size size=1 defined=1") == 1
    _, b = invocation(
        *(tmp_path, "b", path, CLASS_WEIGHT, caplog),
        *("--holm-with", str(a_path), "--holm-size", "5"),
    )
    ours, theirs = b["p"][0], a["p"][0]
    assert theirs < ours
    assert b["p_holm"][0] == pytest.approx(max(5 * theirs, 4 * ours))
    assert b["p_holm"][0] < 1
    line = "paired holm-size size=5 defined=2"
    assert caplog.messages.count(line) == 1
    [contrast] = paired_lines(caplog)
    assert contrast.endswith(" family=5")
    assert " family=5 undefined=0" in caplog.messages[-1]
    order = [caplog.messages.index(each) for each in (line, contrast, caplog.messages[-1])]
    assert order == sorted(order)


def test_paired_refuses_a_size_below_the_family_with_its_joined_files(tmp_path, caplog):
    """One contrast of its own fits a family of 1; the joined file's makes it 2."""
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    argv = ["paired", str(path), "--pair", CLASS_WEIGHT, "--measure", "recall", "--scope", "all"]
    assert run([*argv, "--holm-size", "1"], caplog=caplog)[0] == 0
    assert run([*argv, "--holm-with", str(a_path), "--holm-size", "1"], caplog=caplog) == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        "--holm-size 1 is below the 2 defined p values, those of the --holm-with files included"
    ]


@pytest.mark.parametrize("values", [[0.01], [0.0], [math.nan]])
def test_a_size_too_large_to_convert_is_refused(values: list[float]):
    with pytest.raises(EvaluationError, match="--holm-size is too large"):
        sized_holm(values, size=10**400)


def test_paired_refuses_a_size_too_large_to_convert(tmp_path, caplog):
    path = two_pairs(tmp_path)
    argv = ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"]
    assert run([*argv, "--holm-size", "1" + "0" * 400], caplog=caplog) == (2, "")
    assert "Traceback" not in caplog.text


def test_an_undefined_contrast_under_a_size_leaves_the_others_at_the_full_size(tmp_path, caplog):
    """`smote:none` holds one defined holdout, so it has no p and the family still counts it."""
    values: dict[str, list[float | None]] = {
        "smote": [0.5, 0.6, 0.55, 0.7],
        "none": [0.4, None, None, None],
    }
    values["class-weight"] = [0.4, 0.45, 0.5, 0.4]
    path = write(tmp_path, "scores.csv", [*held(FOUR.holdout_seeds), *series(values)])
    argv = ["paired", str(path), "--pair", "smote:none", "--pair", CLASS_WEIGHT]
    argv += ["--measure", "recall", "--scope", "all", "--holm-size", "2"]
    code, out = run(argv, caplog=caplog)
    assert code == 0
    found = frame(out)
    assert math.isnan(found["p_holm"][0])
    assert found["p_holm"][1] == pytest.approx(2 * found["p"][1])
    assert found["p_holm"][1] < 1
    assert "paired holm-size size=2 defined=1" in caplog.messages
    assert " family=2 undefined=1" in caplog.messages[-1]


def test_a_reading_across_two_runs_takes_the_size(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run_across(across_argv(ours, theirs, "bko:smote", "--holm-size", "3"), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert row["p_holm"] == pytest.approx(3 * row["p"])
    assert row["p_holm"] < 1
    assert "paired holm-size size=3 defined=1" in caplog.messages
    assert " family=3 undefined=0 against=b" in caplog.messages[-1]


@pytest.mark.parametrize("size", ["0", "-1", "2.5", "many"])
def test_a_size_that_is_no_positive_whole_number_is_a_usage_error(tmp_path, size):
    path = two_pairs(tmp_path)
    argv = ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"]
    with pytest.raises(SystemExit) as stopped:
        run([*argv, f"--holm-size={size}"])
    assert stopped.value.code == 2
