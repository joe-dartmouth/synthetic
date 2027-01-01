"""`paired --holm-family`: Holm over a registered family, whose every contrast is a member.

The families here are planted over the fixture's arms. `bko.evaluate.runs_confirmatory.HOLM` holds
the registered ones, and ADR `research/paired-contrast-reading` the reading.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest

from bko.evaluate.runs_confirmatory import HOLM
from tests.test_evaluate_compare import write
from tests.test_evaluate_paired import FOUR, frame, held, invocation, run, series, two_pairs
from tests.test_evaluate_paired_across import OURS, THEIRS, save, scores_file
from tests.test_evaluate_paired_across import across as across_argv
from tests.test_evaluate_paired_across import run as run_across
from tests.test_evaluate_paired_holm_size import apart


pytestmark = pytest.mark.usefixtures("planted")

NONE, CLASS_WEIGHT = "smote:none", "smote:class-weight"
FAMILY = {
    "toy": (
        ("e1", "smote", "none"),
        ("e1", "smote", "class-weight"),
        ("e1", "smote", "adasyn"),
        ("e9", "smote", "none"),
    ),
    "other-run": (("e9", "smote", "none"),),
    "across": (("e1", "bko", "bko"), ("e1", "bko", "none")),
}
TOY = ("--holm-family", "toy")


@pytest.fixture
def planted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bko.evaluate.holm.HOLM", FAMILY)


def _argv(path: object, *pairs: str) -> list[str]:
    given = [part for each in pairs for part in ("--pair", each)]
    return ["paired", str(path), *given, "--measure", "recall", "--scope", "all"]


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def _as_run(path, name: str) -> None:
    """Make the reading beside `path` one of the run `name`."""
    log = path.with_suffix(".log")
    log.write_text(log.read_text("utf-8").replace("run=e1 ", f"run={name} "), "utf-8")


def test_the_size_is_the_familys_and_its_absent_members_are_logged(tmp_path, caplog):
    path = apart(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, NONE, caplog)
    extra = ("--holm-with", str(a_path), *TOY)
    _, b = invocation(tmp_path, "b", path, CLASS_WEIGHT, caplog, *extra)
    ours, theirs = b["p"][0], a["p"][0]
    assert theirs < ours
    assert b["p_holm"][0] == pytest.approx(max(4 * theirs, 3 * ours))
    assert b["p_holm"][0] < 1
    assert caplog.messages.count("paired holm-size size=4 defined=2") == 1
    line = (
        "paired holm-family name=toy size=4 defined=2 "
        "absent=e1:smote:adasyn,e9:smote:none undefined=none"
    )
    assert caplog.messages.count(line) == 1
    assert " family=4 undefined=0" in caplog.messages[-1]


def test_a_whole_family_logs_no_absent_member(tmp_path, caplog, monkeypatch):
    monkeypatch.setitem(FAMILY, "whole", FAMILY["toy"][:2])
    argv = [*_argv(two_pairs(tmp_path), NONE, CLASS_WEIGHT), "--holm-family", "whole"]
    assert run(argv, caplog=caplog)[0] == 0
    line = "paired holm-family name=whole size=2 defined=2 absent=none undefined=none"
    assert line in caplog.messages


@pytest.mark.parametrize("joined", [False, True])
def test_an_undefined_member_is_logged_and_counts(tmp_path, caplog, joined):
    """One contrast holds a single defined holdout, in the invocation or in a joined file."""
    path = apart(tmp_path, none=[0.4, None, None, None])
    if joined:
        a_path, _ = invocation(tmp_path, "a", path, NONE, caplog)
        argv = [*_argv(path, CLASS_WEIGHT), "--holm-with", str(a_path)]
    else:
        argv = _argv(path, CLASS_WEIGHT, NONE)
    code, out = run([*argv, *TOY], caplog=caplog)
    assert code == 0
    found = frame(out)
    assert found["p_holm"][0] == pytest.approx(4 * found["p"][0])
    assert found["p_holm"][0] < 1
    assert "paired holm-size size=4 defined=1" in caplog.messages
    line = (
        "paired holm-family name=toy size=4 defined=1 "
        "absent=e1:smote:adasyn,e9:smote:none undefined=e1:smote:none"
    )
    assert line in caplog.messages


def test_an_own_contrast_outside_the_family_is_refused(tmp_path, caplog):
    path = two_pairs(tmp_path)
    assert run([*_argv(path, NONE, "class-weight:none"), *TOY], caplog=caplog) == (2, "")
    assert _errors(caplog) == [
        "the contrast e1:class-weight:none is no member of the Holm family toy"
    ]


def test_a_member_of_another_run_alone_is_refused(tmp_path, caplog):
    """The family holds `smote:none` of `e9`, not of `e1`."""
    path = two_pairs(tmp_path)
    assert run([*_argv(path, NONE), "--holm-family", "other-run"], caplog=caplog) == (2, "")
    assert _errors(caplog) == [
        "the contrast e1:smote:none is no member of the Holm family other-run"
    ]


def test_a_joined_contrast_outside_the_family_is_refused(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, CLASS_WEIGHT, caplog)
    _as_run(a_path, "e9")
    argv = [*_argv(path, NONE), "--holm-with", str(a_path), *TOY]
    assert run(argv, caplog=caplog) == (2, "")
    assert _errors(caplog) == [
        "the contrast e9:smote:class-weight is no member of the Holm family toy"
    ]


def test_a_joined_member_of_another_run_is_read(tmp_path, caplog):
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, NONE, caplog)
    _as_run(a_path, "e9")
    assert run([*_argv(path, NONE), "--holm-with", str(a_path), *TOY], caplog=caplog)[0] == 0
    assert any(" absent=e1:smote:class-weight,e1:smote:adasyn " in m for m in caplog.messages)


def test_a_member_read_twice_is_refused(tmp_path, caplog):
    """A member counts once, so a second measure of it, here or in a joined file, is refused."""
    path = two_pairs(tmp_path)
    twice = ["the contrast e1:smote:none of the Holm family toy is given twice"]
    assert run([*_argv(path, NONE), "--measure", "auc-pr", *TOY], caplog=caplog) == (2, "")
    assert _errors(caplog) == twice
    a_path, _ = invocation(tmp_path, "a", path, NONE, caplog)
    argv = ["paired", str(path), "--pair", NONE, "--measure", "auc-pr", "--scope", "all"]
    assert run([*argv, "--holm-with", str(a_path), *TOY], caplog=caplog) == (2, "")
    assert _errors(caplog) == twice


def test_a_contrast_across_two_runs_is_no_member(tmp_path, caplog):
    """Every registered contrast is read in one run, so the arms' names alone do not admit it."""
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    argv = across_argv(ours, theirs, "bko:bko", "--holm-family", "across")
    assert run_across(argv, caplog) == (2, "")
    assert _errors(caplog) == [
        "the contrast e1:bko:bko against run b is no member of the Holm family across"
    ]


def test_a_joined_contrast_across_two_runs_is_no_member(tmp_path, caplog):
    """`e1:bko:bko` is a member by its names, and the joined file read it against `b`."""
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run_across(across_argv(ours, theirs, "bko:bko"), caplog)
    assert code == 0
    first = save(tmp_path, "first", out, caplog)
    argv = [*_argv(ours, "bko:none"), "--holm-with", str(first), "--holm-family", "across"]
    assert run_across(argv, caplog) == (2, "")
    assert _errors(caplog) == [
        "the contrast e1:bko:bko against run b is no member of the Holm family across"
    ]


def _joined(tmp_path: Path, caplog, name: str, pair: str, measure: str = "recall") -> list[str]:
    """`--holm-with` a first reading of `pair` in `measure`."""
    argv = ["paired", str(tmp_path / "scores.csv"), "--pair", pair, "--measure", measure]
    code, out = run([*argv, "--scope", "all"], caplog=caplog)
    assert code == 0
    return ["--holm-with", str(save(tmp_path, name, out, caplog))]


def test_a_member_twice_among_the_joined_files_is_refused(tmp_path, caplog):
    path = apart(tmp_path)
    files = _joined(tmp_path, caplog, "a", NONE)
    files += _joined(tmp_path, caplog, "b", NONE, "auc-pr")
    assert run([*_argv(path, CLASS_WEIGHT), *files, *TOY], caplog=caplog) == (2, "")
    assert _errors(caplog) == ["the contrast e1:smote:none of the Holm family toy is given twice"]


def test_every_joined_file_counts_in_the_family(tmp_path, caplog):
    path = apart(tmp_path, adasyn=[0.5, 0.61, 0.5, 0.6])
    files = _joined(tmp_path, caplog, "a", NONE) + _joined(tmp_path, caplog, "b", "smote:adasyn")
    assert run([*_argv(path, CLASS_WEIGHT), *files, *TOY], caplog=caplog)[0] == 0
    line = "paired holm-family name=toy size=4 defined=3 absent=e9:smote:none undefined=none"
    assert line in caplog.messages


def test_a_member_read_the_other_way_round_is_refused(tmp_path, caplog):
    path = apart(tmp_path)
    assert run([*_argv(path, "none:smote"), *TOY], caplog=caplog) == (2, "")
    assert _errors(caplog) == ["the contrast e1:none:smote is no member of the Holm family toy"]


def test_an_unknown_family_is_refused_with_the_known_names(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        run([*_argv(two_pairs(tmp_path), NONE), "--holm-family", "nope"])
    assert stopped.value.code == 2
    said = capsys.readouterr().err
    assert "'nope'" in said
    assert all(name in said for name in FAMILY)


def test_a_family_and_a_size_are_not_given_together(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        run([*_argv(two_pairs(tmp_path), NONE), *TOY, "--holm-size", "4"])
    assert stopped.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


@pytest.mark.parametrize("name", list(HOLM))
def test_a_registered_family_refuses_a_development_contrast(tmp_path, caplog, monkeypatch, name):
    monkeypatch.setattr("bko.evaluate.holm.HOLM", HOLM)
    argv = [*_argv(two_pairs(tmp_path), NONE), "--holm-family", name]
    assert run(argv, caplog=caplog) == (2, "")
    assert _errors(caplog) == [f"the contrast e1:smote:none is no member of the Holm family {name}"]


def test_a_family_with_no_defined_member_writes_no_p(tmp_path, caplog):
    values: dict[str, list[float | None]] = {
        "smote": [0.5, None, None, None],
        "none": [0.4, 0.4, 0.4, 0.4],
    }
    path = write(tmp_path, "scores.csv", [*held(FOUR.holdout_seeds), *series(values)])
    code, out = run([*_argv(path, NONE), *TOY], caplog=caplog)
    assert code == 0
    assert math.isnan(frame(out)["p_holm"][0])
    assert any(" size=4 defined=0 absent=" in m for m in caplog.messages)
