"""`python -m bko.evaluate paired`: any contrast of a run's scores, with p and Holm's adjustment.

ADR `research/paired-contrast-reading` records the reading; `bko.evaluate.paired` holds it.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import logging
import math
import re
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import ttest_1samp

from bko.core.logs import stamped_handler
from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.criteria import corrected_interval
from bko.evaluate.holm import holm
from bko.evaluate.paired import PAIRED_COLUMNS, read, two_sided_p
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Scope, Score, Source
from tests.test_evaluate_compare import UNJUDGED, compared, scores, write


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

FOUR = dataclasses.replace(UNJUDGED, holdout_seeds=(0, 1, 2, 3))
"""A run that judges no criterion, on four holdouts."""

RATIO = 0.25
"""The held-out ratio every fixture writes."""

FIELDS = re.compile(r"mean=(\S+) low=(\S+) high=(\S+) .*?holdouts=(\d+) differing=(\d+)")
"""The interval's text in a `compare` `unjudged` line or a `paired` line."""


def held(holdouts: tuple[int, ...]) -> list[Score]:
    """Each holdout's held-out ratio row."""
    return [
        Score(h, HELD_OUT_ARM, Source.HELD_OUT, Measure.HELD_OUT_RATIO, Scope.ALL, RATIO)
        for h in holdouts
    ]


def series(
    values: dict[str, list[float | None]],
    *,
    measure: Measure = Measure.RECALL,
    source: Source = Source.AUGMENTED,
    scope: Scope = Scope.ALL,
) -> list[Score]:
    """Each arm's scores by holdout 0, 1, ...; None leaves a holdout's row out."""
    return [
        Score(h, arm, source, measure, scope, value)
        for arm, by_holdout in values.items()
        for h, value in enumerate(by_holdout)
        if value is not None
    ]


def run(argv: list[str], experiment=FOUR, caplog=None) -> tuple[int, str]:
    """`main`'s exit code and output for `argv` over `experiment`."""
    out = io.StringIO()
    if caplog is not None:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            code = main(argv, context=Context(experiment=experiment), out=out)
    else:
        code = main(argv, context=Context(experiment=experiment), out=out)
    return code, out.getvalue()


def frame(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[""])


def paired_lines(caplog) -> list[str]:
    return [m for m in caplog.messages if m.startswith("paired arm=")]


@pytest.mark.parametrize("measure", ["recall", "recall-hgb"])
def test_the_interval_is_compares_unjudged_interval(tmp_path, caplog, measure):
    path = write(tmp_path, "panel.csv", scores(panel=True))
    lines = compared(path, UNJUDGED, caplog)
    tag = "unjudged " if measure == "recall" else "unjudged model=hgb "
    line = next(
        line
        for line in lines
        if line.startswith(tag) and f" scope=all arm=smote against=none measure={measure} " in line
    )
    code, _ = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--measure",
            measure,
            "--scope",
            "all",
        ],
        UNJUDGED,
        caplog,
    )
    assert code == 0
    [mine] = paired_lines(caplog)
    ours, theirs = FIELDS.search(mine), FIELDS.search(line)
    assert ours is not None
    assert theirs is not None
    assert ours.groups() == theirs.groups()


def test_confidence_0975_is_the_halved_level():
    d = [0.1, -0.05, 0.2, 0.15]
    found = read(
        {
            ("a", "augmented", "recall", "all"): dict(enumerate(d)),
            ("b", "augmented", "recall", "all"): dict.fromkeys(range(4), 0.0),
        },
        [(("a", "augmented", "recall", "all"), ("b", "augmented", "recall", "all"))],
        holdouts=range(4),
        ratio=RATIO,
        confidence=0.975,
    )
    halved = corrected_interval(d, ratio=RATIO, confidence=0.95, family=2)
    interval = found[0].interval
    assert interval is not None
    assert interval.high == pytest.approx(halved.refuting_high)
    assert interval.low == pytest.approx(2 * halved.mean - halved.refuting_high)


def test_confidence_overrides_the_runs_level(tmp_path, caplog):
    path = two_pairs(tmp_path)
    argv = ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"]
    code, out = run([*argv, "--confidence", "0.8"], caplog=caplog)
    assert code == 0
    row = frame(out).iloc[0]
    assert row["confidence"] == pytest.approx(0.8)
    d = [0.1, 0.15, 0.05, 0.3]
    expected = corrected_interval(d, ratio=RATIO, confidence=0.8, family=1)
    assert (row["low"], row["high"]) == pytest.approx((expected.low, expected.high))
    assert caplog.messages[1].endswith(" confidence=0.8")


def test_a_calibration_measure_and_an_added_source_are_read(tmp_path, caplog):
    rows = [
        *held(FOUR.holdout_seeds),
        *series(
            {"smote": [0.2, 0.3, 0.1, 0.2], "none": [0.1, 0.1, 0.1, 0.1]}, measure=Measure.BRIER
        ),
        *series(
            {"smote": [0.03, 0.05, 0.04, 0.02], "none": [0.01, 0.02, 0.01, 0.02]},
            measure=Measure.DCR_P5,
            source=Source.ADDED,
        ),
    ]
    path = write(tmp_path, "scores.csv", rows)
    pair = ["paired", str(path), "--pair", "smote:none", "--scope", "all"]
    code, out = run([*pair, "--measure", "brier"], caplog=caplog)
    assert code == 0
    assert frame(out)["mean"].tolist() == pytest.approx([0.1])
    code, out = run([*pair, "--measure", "dcr-p5", "--source", "added"], caplog=caplog)
    assert code == 0
    found = frame(out)
    assert found["source"].tolist() == ["added"]
    assert found["mean"].tolist() == pytest.approx([0.02])


def test_a_blank_or_absent_value_is_left_out_and_counted(tmp_path, caplog):
    rows = [
        *held(FOUR.holdout_seeds),
        *series({"smote": [0.5, math.nan, 0.7, None], "none": [0.4, 0.4, 0.4, 0.4]}),
    ]
    path = write(tmp_path, "scores.csv", rows)
    code, out = run(
        ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"],
        caplog=caplog,
    )
    assert code == 0
    row = frame(out).iloc[0]
    assert (row["holdouts"], row["undefined"], row["differing"]) == (2, 2, 2)
    expected = corrected_interval([0.1, 0.3], ratio=RATIO, confidence=0.95, family=1)
    assert row["mean"] == pytest.approx(expected.mean)
    assert row["low"] == pytest.approx(expected.low)


def test_too_few_defined_holdouts_leave_empty_cells_and_a_skip_line(tmp_path, caplog):
    rows = [
        *held(FOUR.holdout_seeds),
        *series({"smote": [0.5, None, None, None], "none": [0.4, 0.4, 0.4, 0.4]}),
        *series(
            {"smote": [0.5, 0.6, 0.5, 0.7], "none": [0.4, 0.4, 0.4, 0.4]}, measure=Measure.AUC_PR
        ),
    ]
    path = write(tmp_path, "scores.csv", rows)
    argv = ["paired", str(path), "--pair", "smote:none", "--measure", "recall"]
    code, out = run([*argv, "--measure", "auc-pr", "--scope", "all"], caplog=caplog)
    assert code == 0
    found = frame(out)
    assert math.isnan(found["mean"][0])
    assert math.isnan(found["p"][0])
    assert math.isnan(found["p_holm"][0])
    assert found["p_holm"][1] == pytest.approx(found["p"][1])
    assert (
        "paired skip arm=smote against=none source=augmented measure=recall scope=all "
        "reason=undefined defined=1 total=4"
    ) in caplog.messages
    assert caplog.messages[-1].startswith("paired rows=2 ")
    assert " family=1 undefined=1" in caplog.messages[-1]


def test_the_p_value_is_the_intervals_dual():
    d = [0.1, -0.05, 0.2, 0.15]
    p = two_sided_p(d, ratio=RATIO)
    assert 0 < p < 1
    interval = corrected_interval(d, ratio=RATIO, confidence=1 - p, family=1)
    assert interval.low == pytest.approx(0, abs=1e-12)


def test_zero_variance_tells_no_difference_from_a_constant_one():
    assert two_sided_p([0.0, 0.0, 0.0], ratio=RATIO) == 1.0  # ruff: ignore[float-equality-comparison]
    assert two_sided_p([0.1, 0.1, 0.1], ratio=RATIO) == 0.0  # ruff: ignore[float-equality-comparison]
    assert two_sided_p([-0.1, -0.1, -0.1], ratio=RATIO) == 0.0  # ruff: ignore[float-equality-comparison]


def test_the_p_value_at_ratio_zero_is_the_one_sample_t_tests():
    d = [0.1, -0.05, 0.2, 0.15]
    assert two_sided_p(d, ratio=0) == pytest.approx(ttest_1samp(d, 0).pvalue)


def test_an_underflowing_scale_reads_as_equal_contrasts():
    assert two_sided_p([0.0, 1e-170], ratio=RATIO) == 0.0  # ruff: ignore[float-equality-comparison]


def test_holm_matches_a_hand_computed_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.6]) == [1.0, 1.0]
    assert holm([]) == []
    found = holm([0.01, math.nan, 0.04])
    assert found[0] == pytest.approx(0.02)
    assert math.isnan(found[1])
    assert found[2] == pytest.approx(0.04)


def test_holm_is_monotone_in_the_sorted_order():
    found = holm([0.001, 0.02, 0.021, 0.5])
    assert found == pytest.approx([0.004, 0.06, 0.06, 0.5])


def two_pairs(tmp_path: Path) -> Path:
    rows = [
        *held(FOUR.holdout_seeds),
        *series(
            {
                "smote": [0.5, 0.6, 0.55, 0.7],
                "none": [0.4, 0.45, 0.5, 0.4],
                "class-weight": [0.5, 0.5, 0.6, 0.6],
            }
        ),
        *series(
            {
                "smote": [0.3, 0.35, 0.3, 0.4],
                "none": [0.3, 0.3, 0.2, 0.3],
                "class-weight": [0.31, 0.3, 0.29, 0.4],
            },
            measure=Measure.AUC_PR,
        ),
    ]
    return write(tmp_path, "scores.csv", rows)


def test_p_holm_covers_the_invocations_defined_contrasts(tmp_path, caplog):
    path = two_pairs(tmp_path)
    code, out = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--pair",
            "smote:class-weight",
            "--measure",
            "recall",
            "--measure",
            "auc-pr",
            "--scope",
            "all",
        ],
        caplog=caplog,
    )
    assert code == 0
    found = frame(out)
    assert list(found.columns) == list(PAIRED_COLUMNS)
    assert list(zip(found["against"], found["measure"], strict=True)) == [
        ("none", "recall"),
        ("none", "auc-pr"),
        ("class-weight", "recall"),
        ("class-weight", "auc-pr"),
    ]
    assert found["p_holm"].tolist() == pytest.approx(holm(found["p"].tolist()))
    assert all(line.endswith(" family=4") for line in paired_lines(caplog))


def invocation(tmp_path: Path, name: str, scores_path: Path, pair: str, caplog, *extra: str):
    """Run `paired` over one pair in recall into `name/paired.csv`, its log beside it."""
    folder = tmp_path / name
    folder.mkdir()
    argv = ["paired", str(scores_path), "--pair", pair, "--measure", "recall", "--scope", "all"]
    code, out = run([*argv, *extra], caplog=caplog)
    assert code == 0
    (folder / "paired.csv").write_text(out, encoding="utf-8")
    (folder / "paired.log").write_text("\n".join(caplog.messages) + "\n", encoding="utf-8")
    return folder / "paired.csv", frame(out)


def test_holm_with_joins_another_invocations_p_values(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    b_path, b = invocation(tmp_path, "b", path, "smote:class-weight", caplog)
    union = holm([a["p"][0], b["p"][0]])
    _, a_joined = invocation(tmp_path, "aj", path, "smote:none", caplog, "--holm-with", str(b_path))
    assert a_joined["p_holm"][0] == pytest.approx(union[0])
    holm_line = r"paired holm-with path=\S+ sha256=[0-9a-f]{64} run=e1 defined=1$"
    assert re.search(holm_line, caplog.text, re.MULTILINE)
    _, b_joined = invocation(
        tmp_path, "bj", path, "smote:class-weight", caplog, "--holm-with", str(a_path)
    )
    assert b_joined["p_holm"][0] == pytest.approx(union[1])
    assert paired_lines(caplog)[0].endswith(" family=2")


def test_holm_with_joins_another_runs_file(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    log.write_text(
        log.read_text(encoding="utf-8").replace("paired run=e1 ", "paired run=e9 "),
        encoding="utf-8",
    )
    _, b = invocation(tmp_path, "b", path, "smote:class-weight", caplog, "--holm-with", str(a_path))
    union = holm([a["p"][0], b["p"][0]])
    assert b["p_holm"][0] == pytest.approx(union[1])
    assert re.search(
        r"paired holm-with path=\S+ sha256=[0-9a-f]{64} run=e9 defined=1$",
        caplog.text,
        re.MULTILINE,
    )
    assert paired_lines(caplog)[0].endswith(" family=2")


def test_holm_with_reads_the_same_pair_of_another_run_as_a_second_contrast(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    log.write_text(
        log.read_text(encoding="utf-8").replace("paired run=e1 ", "paired run=e9 "),
        encoding="utf-8",
    )
    _, b = invocation(tmp_path, "b", path, "smote:none", caplog, "--holm-with", str(a_path))
    assert b["p_holm"][0] == pytest.approx(holm([a["p"][0], b["p"][0]])[1])
    assert paired_lines(caplog)[0].endswith(" family=2")


def test_holm_with_refuses_a_file_without_its_log(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    a_path.with_suffix(".log").unlink()
    code, _ = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:class-weight",
            "--measure",
            "recall",
            "--scope",
            "all",
            "--holm-with",
            str(a_path),
        ],
        caplog=caplog,
    )
    assert code == 2


def test_holm_with_refuses_a_contrast_read_twice(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    code, _ = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--measure",
            "recall",
            "--scope",
            "all",
            "--holm-with",
            str(a_path),
        ],
        caplog=caplog,
    )
    assert code == 2
    assert "twice" in caplog.text


def restamp(path: Path) -> None:
    """Rewrite the closing sha256 of `path`'s sibling log to that of the CSV now at `path`."""
    log = path.with_suffix(".log")
    text = re.sub(
        r"paired rows=(\d+) sha256=[0-9a-f]{64}",
        lambda m: f"paired rows={m[1]} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}",
        log.read_text(encoding="utf-8"),
    )
    log.write_text(text, encoding="utf-8")


def with_p(path: Path, value: str) -> None:
    """Rewrite the first row's `p` of the paired CSV at `path` to `value`."""
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    rows[1][PAIRED_COLUMNS.index("p")] = value
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    path.write_text(out.getvalue(), encoding="utf-8")
    restamp(path)


def holm_with(path: Path, other: Path, caplog) -> tuple[int, str]:
    """Read smote:class-weight in recall with `--holm-with other`."""
    argv = ["paired", str(path), "--pair", "smote:class-weight", "--measure", "recall"]
    return run([*argv, "--scope", "all", "--holm-with", str(other)], caplog=caplog)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.2", "1.7", "x"])
def test_holm_with_refuses_a_p_that_is_not_a_probability(tmp_path, caplog, value):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    with_p(a_path, value)
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (3, "")
    assert repr(value) in caplog.messages[-1]


def test_holm_with_skips_a_blank_p(tmp_path, caplog):
    rows = [
        *held(FOUR.holdout_seeds),
        *series(
            {
                "smote": [0.5, None, None, None],
                "none": [0.4, 0.4, 0.4, 0.4],
                "class-weight": [0.5, 0.5, 0.6, 0.6],
            }
        ),
    ]
    path = write(tmp_path, "scores.csv", rows)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    assert math.isnan(a["p"][0])
    argv = ["paired", str(path), "--pair", "class-weight:none", "--measure", "recall"]
    code, _ = run([*argv, "--scope", "all", "--holm-with", str(a_path)], caplog=caplog)
    assert code == 0
    assert re.search(
        r"paired holm-with path=\S+ sha256=[0-9a-f]{64} run=e1 defined=0$",
        caplog.text,
        re.MULTILINE,
    )
    assert paired_lines(caplog)[0].endswith(" family=1")


def test_holm_with_refuses_a_ragged_row(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    a_path.write_text(a_path.read_text(encoding="utf-8") + "smote,none\n", encoding="utf-8")
    restamp(a_path)
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (3, "")
    assert "fields" in caplog.messages[-1]


def test_holm_with_refuses_a_field_over_the_csv_limit(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    with_p(a_path, "0" * 200_000)
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (3, "")


def test_holm_with_refuses_a_log_that_closes_on_another_sha256(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    wrong = "0" * 64
    log.write_text(
        re.sub(r"(paired rows=\d+ sha256=)[0-9a-f]{64}", rf"\g<1>{wrong}", log.read_text("utf-8")),
        encoding="utf-8",
    )
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (2, "")
    digest = hashlib.sha256(a_path.read_bytes()).hexdigest()
    assert wrong in caplog.messages[-1]
    assert digest in caplog.messages[-1]


def test_holm_with_refuses_a_log_without_a_closing_line(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    kept = [x for x in log.read_text("utf-8").splitlines() if not x.startswith("paired rows=")]
    log.write_text("\n".join(kept) + "\n", encoding="utf-8")
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (2, "")
    assert "closing `paired rows=` lines" in caplog.messages[-1]


def test_holm_with_refuses_a_log_that_is_not_utf8(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    log.write_bytes(log.read_bytes() + b"\xff\xfe\n")
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (2, "")
    assert "not UTF-8" in caplog.messages[-1]


def test_holm_with_reads_a_stamped_stderr_log(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    stream = io.StringIO()
    handler = stamped_handler(stream)
    for message in log.read_text(encoding="utf-8").splitlines():
        record = logging.LogRecord("bko.evaluate.paired", logging.INFO, "", 0, message, None, None)
        handler.handle(record)
    stamped = stream.getvalue()
    assert re.search(r"^\S+ \S+ INFO bko\.evaluate\.paired: paired rows=", stamped, re.MULTILINE)
    log.write_text(stamped, encoding="utf-8")
    _, b = invocation(tmp_path, "b", path, "smote:class-weight", caplog, "--holm-with", str(a_path))
    assert b["p_holm"][0] == pytest.approx(holm([a["p"][0], b["p"][0]])[1])


def test_two_holm_with_files_of_one_run_holding_a_contrast_are_refused(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    b_path, _ = invocation(tmp_path, "b", path, "smote:none", caplog)
    for file in (a_path, b_path):
        log = file.with_suffix(".log")
        log.write_text(
            log.read_text(encoding="utf-8").replace("paired run=e1 ", "paired run=e9 "),
            encoding="utf-8",
        )
    argv = ["paired", str(path), "--pair", "smote:class-weight", "--measure", "recall"]
    argv += ["--scope", "all", "--holm-with", str(a_path), "--holm-with", str(b_path)]
    code, _ = run(argv, caplog=caplog)
    assert code == 2
    assert "twice" in caplog.text


def test_two_holm_with_files_of_two_runs_holding_a_contrast_are_two_contrasts(tmp_path, caplog):
    path = two_pairs(tmp_path)
    files = []
    for name, named in (("a", "e8"), ("b", "e9")):
        file, _ = invocation(tmp_path, name, path, "smote:none", caplog)
        log = file.with_suffix(".log")
        log.write_text(
            log.read_text(encoding="utf-8").replace("paired run=e1 ", f"paired run={named} "),
            encoding="utf-8",
        )
        files.append(str(file))
    argv = ["paired", str(path), "--pair", "smote:class-weight", "--measure", "recall"]
    code, _ = run(
        [*argv, "--scope", "all", *("--holm-with", files[0], "--holm-with", files[1])],
        caplog=caplog,
    )
    assert code == 0
    assert paired_lines(caplog)[0].endswith(" family=3")


@pytest.mark.parametrize("lines", [0, 2])
def test_holm_with_refuses_a_log_without_exactly_one_run_line(tmp_path, caplog, lines):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    log = a_path.with_suffix(".log")
    text = log.read_text(encoding="utf-8")
    [line] = [line for line in text.splitlines() if line.startswith("paired run=")]
    others = text.replace(line + "\n", "")
    log.write_text(others + (line + "\n") * lines, encoding="utf-8")
    code, out = holm_with(path, a_path, caplog)
    assert (code, out) == (2, "")
    assert f"holds {lines} `paired run=` lines" in caplog.messages[-1]


@pytest.mark.parametrize(
    ("pair", "measure", "scope", "named"),
    [
        ("smote:real", "recall", "all", "real"),
        ("smote:none", "precision", "all", "precision"),
        ("smote:none", "recall", "flagged-subgroups", "flagged-subgroups"),
    ],
    ids=["arm", "measure", "scope"],
)
def test_a_missing_arm_measure_or_scope_exits_two(tmp_path, caplog, pair, measure, scope, named):
    path = two_pairs(tmp_path)
    code, out = run(
        ["paired", str(path), "--pair", pair, "--measure", measure, "--scope", scope],
        caplog=caplog,
    )
    assert (code, out) == (2, "")
    assert named in caplog.messages[-1]


def test_other_holdouts_exit_two(tmp_path, caplog):
    path = two_pairs(tmp_path)
    code, out = run(
        ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"],
        UNJUDGED,
        caplog,
    )
    assert (code, out) == (2, "")
    assert "holdouts" in caplog.messages[-1]


@pytest.mark.parametrize("which", ["scores", "holm-with", "counts"])
def test_a_file_of_other_columns_exits_three(tmp_path, caplog, which):
    path = two_pairs(tmp_path)
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n", encoding="utf-8")
    other.with_suffix(".log").write_text("paired run=e1 input=scores\n", encoding="utf-8")
    argv = ["--pair", "smote:none", "--measure", "recall", "--scope", "all"]
    if which == "scores":
        argv = ["paired", str(other), *argv]
    elif which == "counts":
        counts = ["--kind", "code-overlap", "--ratio-from", str(path)]
        argv = ["paired", str(path), "--pair", "smote:none", *counts]
    else:
        argv = ["paired", str(path), *argv, "--holm-with", str(other)]
    code, out = run(argv, caplog=caplog)
    assert (code, out) == (3, "")


def test_the_log_opens_with_versions_and_closes_with_the_csvs_sha256(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr("bko.core.versions.commit", lambda: ("0123abc", False))
    path = two_pairs(tmp_path)
    code, out = run(
        ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"],
        caplog=caplog,
    )
    assert code == 0
    messages = caplog.messages
    assert messages[0].startswith("versions commit=")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert messages[1] == (
        f"paired run=e1 input=scores path={path} sha256={sha} holdouts=4 confidence=0.95"
    )
    assert messages[-1] == (
        f"paired rows=1 sha256={hashlib.sha256(out.encode()).hexdigest()} family=1 undefined=0"
    )


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--pair", "smote", "--measure", "recall", "--scope", "all"], "ARM:AGAINST"),
        (["--pair", "smote:", "--measure", "recall", "--scope", "all"], "ARM:AGAINST"),
        (["--pair", "smote:smote", "--measure", "recall", "--scope", "all"], "one arm twice"),
        (
            [
                "--pair",
                "smote:none",
                "--pair",
                "smote:none",
                "--measure",
                "recall",
                "--scope",
                "all",
            ],
            "a --pair is given twice",
        ),
        (
            [
                "--pair",
                "smote:none",
                "--measure",
                "recall",
                "--measure",
                "recall",
                "--scope",
                "all",
            ],
            "a --measure is given twice",
        ),
        (["--pair", "smote:none", "--measure", "recall"], "needs --scope"),
        (["--pair", "smote:none", "--measure", "nonsense", "--scope", "all"], "nonsense"),
        (
            ["--pair", "smote:none", "--measure", "recall", "--scope", "all", "--confidence", "1"],
            "strictly between 0 and 1",
        ),
        (
            ["--pair", "smote:none", "--measure", "recall", "--scope", "all", "--confidence", "x"],
            "strictly between 0 and 1",
        ),
        (["--measure", "recall", "--scope", "all"], "--pair"),
    ],
    ids=[
        "no-colon",
        "empty-against",
        "same-arm",
        "repeated-pair",
        "repeated-measure",
        "no-scope",
        "unknown-measure",
        "confidence-one",
        "confidence-text",
        "no-pair",
    ],
)
def test_usage_errors_exit_two(tmp_path, caplog, capsys, argv, message):
    path = two_pairs(tmp_path)
    try:
        code, out = run(["paired", str(path), *argv], caplog=caplog)
    except SystemExit as exc:
        code, out = exc.code, ""
    assert (code, out) == (2, "")
    assert message in caplog.text + capsys.readouterr().err


def test_scores_with_no_held_out_ratio_exit_two(tmp_path, caplog):
    rows = series({"smote": [0.5, 0.6, 0.5, 0.7], "none": [0.4, 0.4, 0.4, 0.4]})
    path = write(tmp_path, "scores.csv", rows)
    code, _ = run(
        ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"],
        caplog=caplog,
    )
    assert code == 2
    assert "held-out ratio" in caplog.messages[-1]


COUNTS: dict[tuple[str, str], list[int | None]] = {
    ("smote", "narrow-without-broad"): [3, 4, 2, 5],
    ("none", "narrow-without-broad"): [1, 1, 2, 1],
    ("smote", "code-overlap"): [0, 2, 1, 1],
    ("none", "code-overlap"): [0, 0, 0, 1],
}
"""Each arm and kind's count by holdout 0 to 3."""

ROWS = {"smote": [10, 10, 12, 10], "none": [0, 0, 0, 0]}
"""Each arm's fill size by holdout."""


def counts_file(tmp_path: Path, counts=COUNTS, rows=ROWS) -> Path:
    """A `contradictions --rows` CSV of `counts`; None writes a blank count."""
    lines = ["holdout,arm,rows,kind,count"]
    for holdout in range(4):
        for (arm, kind), values in counts.items():
            value = values[holdout]
            lines.append(
                f"{holdout},{arm},{rows[arm][holdout]},{kind},{'' if value is None else value}"
            )
    path = tmp_path / "contradictions.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def ratio_file(tmp_path: Path) -> Path:
    return write(tmp_path, "scores.csv", held(FOUR.holdout_seeds))


def counted(tmp_path: Path, caplog, *argv: str, counts=COUNTS) -> tuple[int, str]:
    path = counts_file(tmp_path, counts)
    ratio = ratio_file(tmp_path)
    return run(
        ["paired", str(path), "--pair", "smote:none", *argv, "--ratio-from", str(ratio)],
        caplog=caplog,
    )


def test_counts_read_a_kinds_contrast_at_the_scores_ratio(tmp_path, caplog):
    code, out = counted(tmp_path, caplog, "--kind", "narrow-without-broad")
    assert code == 0
    row = frame(out).iloc[0]
    assert (row["source"], row["measure"], row["scope"]) == (
        "added",
        "narrow-without-broad",
        "all",
    )
    expected = corrected_interval([2, 3, 0, 4], ratio=RATIO, confidence=0.95, family=1)
    assert (row["mean"], row["low"], row["high"]) == pytest.approx(
        (expected.mean, expected.low, expected.high)
    )
    assert row["p"] == pytest.approx(two_sided_p([2, 3, 0, 4], ratio=RATIO))
    assert (row["holdouts"], row["differing"], row["undefined"]) == (4, 3, 0)
    ratio = tmp_path / "scores.csv"
    sha = hashlib.sha256(ratio.read_bytes()).hexdigest()
    assert f"paired ratio=0.25 path={ratio} sha256={sha}" in caplog.messages
    assert "paired sizes arm=smote against=none holdouts=4 differing=4" in caplog.messages
    assert caplog.messages[1].startswith("paired run=e1 input=counts ")


def test_total_reads_the_sum_of_the_kinds(tmp_path, caplog):
    code, out = counted(
        tmp_path, caplog, "--kind", "narrow-without-broad", "--kind", "code-overlap", "--total"
    )
    assert code == 0
    found = frame(out)
    assert found["measure"].tolist() == ["narrow-without-broad+code-overlap"]
    assert found["mean"].tolist() == pytest.approx([(2 + 5 + 1 + 4) / 4])


def test_a_blank_count_is_left_out_and_counted(tmp_path, caplog):
    counts = dict(COUNTS)
    counts["smote", "code-overlap"] = [0, None, 1, 1]
    code, out = counted(tmp_path, caplog, "--kind", "code-overlap", counts=counts)
    assert code == 0
    row = frame(out).iloc[0]
    assert (row["holdouts"], row["undefined"]) == (3, 1)
    assert row["mean"] == pytest.approx((0 + 1 + 0) / 3)
    code, out = counted(
        tmp_path,
        caplog,
        "--kind",
        "narrow-without-broad",
        "--kind",
        "code-overlap",
        "--total",
        counts=counts,
    )
    assert code == 0
    assert frame(out)["undefined"].tolist() == [1]


def test_counts_need_a_ratio_file_and_scores_refuse_one(tmp_path, caplog):
    path = counts_file(tmp_path)
    ratio = ratio_file(tmp_path)
    code, out = run(
        ["paired", str(path), "--pair", "smote:none", "--kind", "code-overlap"], caplog=caplog
    )
    assert (code, out) == (2, "")
    assert "--ratio-from" in caplog.messages[-1]
    (tmp_path / "scores").mkdir()
    scores_path = two_pairs(tmp_path / "scores")
    code, out = run(
        [
            "paired",
            str(scores_path),
            "--pair",
            "smote:none",
            "--measure",
            "recall",
            "--scope",
            "all",
            "--ratio-from",
            str(ratio),
        ],
        caplog=caplog,
    )
    assert (code, out) == (2, "")
    assert "--ratio-from" in caplog.messages[-1]


@pytest.mark.parametrize(
    "argv",
    [
        ["--kind", "code-overlap", "--scope", "all"],
        ["--kind", "code-overlap", "--source", "added"],
        ["--kind", "code-overlap", "--total"],
        ["--kind", "code-overlap", "--kind", "code-overlap"],
    ],
    ids=["scope", "source", "total-of-one", "repeated-kind"],
)
def test_scope_with_kind_exits_two(tmp_path, caplog, argv):
    code, out = counted(tmp_path, caplog, *argv)
    assert (code, out) == (2, "")


def test_total_with_measure_exits_two(tmp_path, caplog):
    path = two_pairs(tmp_path)
    code, out = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--measure",
            "recall",
            "--scope",
            "all",
            "--total",
        ],
        caplog=caplog,
    )
    assert (code, out) == (2, "")
    assert "--total" in caplog.messages[-1]


def test_total_refuses_an_arm_that_lacks_a_kind(tmp_path, caplog):
    counts = {key: value for key, value in COUNTS.items() if key != ("none", "code-overlap")}
    code, out = counted(
        tmp_path,
        caplog,
        "--kind",
        "narrow-without-broad",
        "--kind",
        "code-overlap",
        "--total",
        counts=counts,
    )
    assert (code, out) == (2, "")
    assert "arm=none" in caplog.messages[-1]


@pytest.mark.parametrize(
    "argv",
    [
        ["--kind", "nonsense"],
        ["--kind", "code-overlap", "--measure", "recall", "--scope", "all"],
    ],
    ids=["unknown-kind", "kind-and-measure"],
)
def test_counts_usage_errors_exit_two(tmp_path, caplog, argv):
    with pytest.raises(SystemExit) as exc:
        counted(tmp_path, caplog, *argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("0,smote,10,code-overlap,0\n", "0,smote,10,code-overlap,0\n0,smote,10,code-overlap,0\n"),
        ("0,smote,10,code-overlap,0\n", "0,smote,10,code-overlap,0.5\n"),
        ("0,smote,10,code-overlap,0\n", "0,smote,10,code-overlap,x\n"),
        ("0,smote,10,code-overlap,0\n", "0,smote,10,code-overlap,-1\n"),
        ("0,smote,10,code-overlap,0\n", "0,smote,10,no-such-kind,0\n"),
        ("0,smote,10,code-overlap,0\n", "zero,smote,10,code-overlap,0\n"),
        ("0,smote,10,code-overlap,0\n", "0,smote,11,code-overlap,0\n"),
        ("0,smote,10,code-overlap,0\n", f"0,smote,10,code-overlap,{'9' * 400}\n"),
        ("0,smote,10,code-overlap,0\n", f"{'9' * 5000},smote,10,code-overlap,0\n"),
        ("0,smote,10,code-overlap,0\n", f"0,smote,10,code-overlap,{'9' * 200_000}\n"),
    ],
    ids=[
        "repeated",
        "fraction",
        "text",
        "negative",
        "kind",
        "holdout",
        "rows-differ",
        "huge-count",
        "huge-holdout",
        "over-field-limit",
    ],
)
def test_a_malformed_counts_file_exits_three(tmp_path, caplog, old, new):
    path = counts_file(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    code, out = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--kind",
            "narrow-without-broad",
            "--ratio-from",
            str(ratio_file(tmp_path)),
        ],
        caplog=caplog,
    )
    assert (code, out) == (3, "")


def test_counts_of_other_holdouts_exit_two(tmp_path, caplog):
    path = counts_file(tmp_path)
    code, out = run(
        [
            "paired",
            str(path),
            "--pair",
            "smote:none",
            "--kind",
            "code-overlap",
            "--ratio-from",
            str(ratio_file(tmp_path)),
        ],
        UNJUDGED,
        caplog,
    )
    assert (code, out) == (2, "")
