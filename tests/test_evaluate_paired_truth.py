"""`python -m bko.evaluate paired --fidelity`: contrasts of a `truth` CSV's fidelity measures.

ADR `research/paired-contrast-reading` (Decision 8) records the reading;
`bko.evaluate.paired_inputs.truth_series` parses the file and `bko.evaluate.paired` reads it.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bko.evaluate.errors import ScoresFormatError
from bko.evaluate.holm import holm
from bko.evaluate.paired import read
from bko.evaluate.paired_inputs import TRUTH_SCOPE, truth_series
from tests.test_evaluate_compare import UNJUDGED
from tests.test_evaluate_paired import FOUR, RATIO, frame, held, run, write


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

MEASURES = ("column-shapes", "column-pair-trends")
"""The aggregate measures a `truth` CSV writes on rows with an empty `column`."""

VALUES: dict[tuple[str, str], list[float | None]] = {
    ("smote", "column-shapes"): [0.9, 0.8, 0.85, 0.95],
    ("none", "column-shapes"): [0.7, 0.75, 0.7, 0.8],
    ("smote", "column-pair-trends"): [0.6, 0.65, 0.7, 0.6],
    ("none", "column-pair-trends"): [0.5, 0.5, 0.55, 0.6],
}
"""Each arm and measure's value by holdout 0 to 3; None writes a blank value."""

ROWS = {"smote": [10, 10, 12, 10], "none": [3, 3, 3, 3]}
"""Each arm's rows in the removed cell by holdout."""


def truth_text(values=VALUES, rows=ROWS) -> str:
    """A `truth` CSV of `values`, with one per-column `column-shape` row per arm and holdout."""
    lines = ["holdout,arm,rows,measure,column,value"]
    for holdout in range(4):
        for (arm, measure), by_holdout in values.items():
            value = by_holdout[holdout]
            blank = "" if value is None else repr(value)
            lines.append(f"{holdout},{arm},{rows[arm][holdout]},{measure},,{blank}")
        lines.extend(f"{holdout},{arm},{rows[arm][holdout]},column-shape,age,0.123" for arm in rows)
    return "\n".join(lines) + "\n"


def truth_file(tmp_path: Path, text: str | None = None) -> Path:
    path = tmp_path / "truth.csv"
    path.write_text(truth_text() if text is None else text, encoding="utf-8")
    return path


def ratio_file(tmp_path: Path) -> Path:
    return write(tmp_path, "scores.csv", held(FOUR.holdout_seeds))


def fidelity(tmp_path: Path, caplog, *argv: str, text: str | None = None) -> tuple[int, str]:
    path = truth_file(tmp_path, text)
    ratio = ratio_file(tmp_path)
    return run(
        ["paired", str(path), "--pair", "smote:none", *argv, "--ratio-from", str(ratio)],
        caplog=caplog,
    )


def test_an_aggregate_row_becomes_a_series_value():
    series, sizes = truth_series(truth_text(), ["column-shapes"])
    assert set(series) == {
        ("smote", "added", "column-shapes", TRUTH_SCOPE),
        ("none", "added", "column-shapes", TRUTH_SCOPE),
    }
    assert series["smote", "added", "column-shapes", TRUTH_SCOPE] == {
        0: 0.9,
        1: 0.8,
        2: 0.85,
        3: 0.95,
    }
    assert sizes == {"smote": dict(enumerate(ROWS["smote"])), "none": dict(enumerate(ROWS["none"]))}
    assert TRUTH_SCOPE == "removed-cell"


def test_a_per_column_row_is_not_read():
    series, _ = truth_series(truth_text(), ["column-shape", *MEASURES])
    assert all(measure != "column-shape" for _, _, measure, _ in series)
    assert series["none", "added", "column-pair-trends", TRUTH_SCOPE][0] == pytest.approx(0.5)


def test_a_blank_value_is_nan():
    values = dict(VALUES)
    values["smote", "column-shapes"] = [0.9, None, 0.85, 0.95]
    series, _ = truth_series(truth_text(values), ["column-shapes"])
    assert math.isnan(series["smote", "added", "column-shapes", TRUTH_SCOPE][1])


ROW = "0,smote,10,column-shapes,,0.9\n"
"""The first aggregate row of `truth_text()`."""

PER_COLUMN = "0,smote,10,column-shape,age,0.123\n"
"""The first per-column row of `truth_text()`."""


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (
            "holdout,arm,rows,measure,column,value",
            "holdout,arm,size,measure,column,value",
            "columns",
        ),
        (ROW, "0,smote,10,column-shapes,0.9\n", "holds 5 fields"),
        (ROW, "zero,smote,10,column-shapes,,0.9\n", "truth line 2 holds 'zero'.*whole"),
        (ROW, "0,smote,1.5,column-shapes,,0.9\n", "truth line 2 holds '1.5'.*whole"),
        (ROW, "0,smote,10,column-shapes,,high\n", "'high'.*finite"),
        (ROW, "0,smote,10,column-shapes,,inf\n", "'inf'.*finite"),
        (ROW, "0,,10,column-shapes,,0.9\n", "empty arm"),
        (ROW, "0,smote,11,column-shapes,,0.9\n", "second rows"),
        (PER_COLUMN, "0,smote,10,column-shape,age,x\n", "'x'.*finite"),
        (PER_COLUMN, "0,smote,11,column-shape,age,0.123\n", "second rows"),
    ],
    ids=[
        "columns",
        "width",
        "holdout",
        "rows",
        "value",
        "infinite",
        "empty-arm",
        "two-rows",
        "per-column-value",
        "per-column-rows",
    ],
)
def test_other_columns_are_refused(old, new, match):
    text = truth_text()
    assert old in text
    with pytest.raises(ScoresFormatError, match=match):
        truth_series(text.replace(old, new, 1), MEASURES)


def test_an_empty_file_is_refused():
    with pytest.raises(ScoresFormatError, match="the truth file is empty"):
        truth_series("", MEASURES)


def test_a_repeated_holdout_arm_and_measure_is_refused():
    text = truth_text()
    row = "0,smote,10,column-shapes,,0.9\n"
    with pytest.raises(ScoresFormatError, match="repeats"):
        truth_series(text.replace(row, row + row, 1), MEASURES)
    other = "0,smote,10,column-shape,age,0.123\n"
    truth_series(text.replace(other, other + other, 1), MEASURES)


def test_a_fidelity_contrast_has_the_corrected_interval(tmp_path, caplog):
    code, out = fidelity(
        tmp_path, caplog, "--fidelity", "column-shapes", "--fidelity", "column-pair-trends"
    )
    assert code == 0
    found = frame(out)
    assert found["measure"].tolist() == list(MEASURES)
    assert set(found["source"]) == {"added"}
    assert set(found["scope"]) == {TRUTH_SCOPE}
    series, _ = truth_series(truth_text(), MEASURES)
    pairs = [
        (("smote", "added", m, TRUTH_SCOPE), ("none", "added", m, TRUTH_SCOPE)) for m in MEASURES
    ]
    expected = read(series, pairs, holdouts=FOUR.holdout_seeds, ratio=RATIO, confidence=0.95)
    assert found["mean"].tolist() == pytest.approx([0.55 / 4, 0.4 / 4])
    for (_, row), want in zip(found.iterrows(), expected, strict=True):
        assert want.interval is not None
        assert (row["mean"], row["low"], row["high"], row["p"], row["p_holm"]) == pytest.approx(
            (want.interval.mean, want.interval.low, want.interval.high, want.p, want.p_holm)
        )
        assert (row["holdouts"], row["undefined"]) == (4, 0)
    assert caplog.messages[1].startswith("paired run=e1 input=truth ")
    assert "paired sizes arm=smote against=none holdouts=4 differing=4" in caplog.messages


def test_fidelity_needs_ratio_from(tmp_path, caplog):
    path = truth_file(tmp_path)
    code, out = run(
        ["paired", str(path), "--pair", "smote:none", "--fidelity", "column-shapes"],
        caplog=caplog,
    )
    assert (code, out) == (2, "")
    assert "--ratio-from" in caplog.messages[-1]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--fidelity", "column-shapes", "--scope", "all"], "takes no --scope"),
        (["--fidelity", "column-shapes", "--source", "added"], "takes no --scope"),
        (
            ["--fidelity", "column-shapes", "--fidelity", "column-pair-trends", "--total"],
            "takes no --scope",
        ),
        (["--fidelity", "column-shapes", "--fidelity", "column-shapes"], "given twice"),
    ],
    ids=["scope", "source", "total", "repeated"],
)
def test_fidelity_takes_no_scope_source_or_total(tmp_path, caplog, argv, message):
    code, out = fidelity(tmp_path, caplog, *argv)
    assert (code, out) == (2, "")
    assert message in caplog.messages[-1]


def test_a_measure_the_file_lacks_is_refused(tmp_path, caplog):
    values = {key: by for key, by in VALUES.items() if key[1] == "column-shapes"}
    text = truth_text(values)
    code, out = fidelity(tmp_path, caplog, "--fidelity", "column-pair-trends", text=text)
    assert (code, out) == (2, "")
    assert "column-pair-trends" in caplog.messages[-1]


def test_an_arm_the_file_lacks_is_refused(tmp_path, caplog):
    values = {key: by for key, by in VALUES.items() if key[0] == "smote"}
    text = truth_text(values, {"smote": ROWS["smote"]})
    code, out = fidelity(tmp_path, caplog, "--fidelity", "column-shapes", text=text)
    assert (code, out) == (2, "")
    assert "none" in caplog.messages[-1]


def test_holm_with_joins_another_fidelity_reading(tmp_path, caplog):
    folder = tmp_path / "a"
    folder.mkdir()
    code, out = fidelity(tmp_path, caplog, "--fidelity", "column-shapes")
    assert code == 0
    (folder / "paired.csv").write_text(out, encoding="utf-8")
    (folder / "paired.log").write_text("\n".join(caplog.messages) + "\n", encoding="utf-8")
    first = frame(out)["p"][0]
    code, out = fidelity(
        tmp_path,
        caplog,
        "--fidelity",
        "column-pair-trends",
        "--holm-with",
        str(folder / "paired.csv"),
    )
    assert code == 0
    second = frame(out)
    assert second["p_holm"][0] == pytest.approx(holm([first, second["p"][0]])[1])


@pytest.mark.parametrize(
    "argv",
    [
        ["--fidelity", "column-shape"],
        ["--fidelity", "column-shapes", "--kind", "code-overlap"],
        ["--fidelity", "column-shapes", "--measure", "recall"],
    ],
    ids=["per-column", "with-kind", "with-measure"],
)
def test_fidelity_usage_errors_exit_two(tmp_path, caplog, argv):
    with pytest.raises(SystemExit) as exc:
        fidelity(tmp_path, caplog, *argv)
    assert exc.value.code == 2


def test_an_undefined_holdout_is_counted_not_read(tmp_path, caplog):
    values = dict(VALUES)
    values["none", "column-shapes"] = [0.7, None, 0.7, 0.8]
    code, out = fidelity(tmp_path, caplog, "--fidelity", "column-shapes", text=truth_text(values))
    assert code == 0
    row = frame(out).iloc[0]
    assert (row["holdouts"], row["undefined"]) == (3, 1)
    assert row["mean"] == pytest.approx(((0.9 - 0.7) + (0.85 - 0.7) + (0.95 - 0.8)) / 3)
    assert " undefined=1 " in next(m for m in caplog.messages if m.startswith("paired arm="))
    assert caplog.messages[-1].endswith(" undefined=0")


def test_the_files_holdouts_must_be_the_runs(tmp_path, caplog):
    path = truth_file(tmp_path)
    code, out = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--fidelity",
            "column-shapes",
            "--ratio-from",
            str(ratio_file(tmp_path)),
        ],
        UNJUDGED,
        caplog,
    )
    assert (code, out) == (2, "")
    assert "holdouts" in caplog.messages[-1]


def test_a_malformed_truth_file_exits_three(tmp_path, caplog):
    text = truth_text().replace("0,smote,10,column-shapes,,0.9\n", "0,smote,10,column-shapes,,x\n")
    code, out = fidelity(tmp_path, caplog, "--fidelity", "column-shapes", text=text)
    assert (code, out) == (3, "")
