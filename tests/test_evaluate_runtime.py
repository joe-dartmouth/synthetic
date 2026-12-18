"""Runtime settings: one `runtime` line per command after `versions`, counts of at least 1."""

from __future__ import annotations

import argparse
import dataclasses
import io
import logging

import pytest

import bko.evaluate.reference as reference_module
from bko.evaluate.__main__ import main
from bko.evaluate.arguments import parser
from bko.evaluate.experiment import REAL_ARM
from bko.evaluate.runtime import RUNTIME, Runtime, from_args, running
from tests._membership_fixtures import context, privacy
from tests.test_evaluate_panel import FAST_PANEL
from tests.test_evaluate_shared import FORMAT


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


REFUSALS = {
    "0": "must be at least 1, not 0",
    "-1": "must be at least 1, not -1",
    "two": "not a whole number: 'two'",
}
"""What the parser says after `argument --<flag>: ` for each refused count."""


def _runtime_line(messages: list[str]) -> str:
    """The command's one `runtime` message, which follows its `versions` message."""
    found = [i for i, m in enumerate(messages) if m.startswith("runtime ")]
    assert len(found) == 1, messages
    versions = [i for i, m in enumerate(messages) if m.startswith("versions ")]
    assert versions == [found[0] - 1]
    return messages[found[0]]


def test_default_is_1_and_logged_once_on_its_own_line(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(
        reference_module, "REFERENCE", {**reference_module.REFERENCE, "e1": REAL_ARM}
    )
    ctx = context(tmp_path)
    folder, store = tmp_path / "run", tmp_path / "run.jsonl"
    folder.mkdir()
    data = ["--data-dir", str(tmp_path / "data")]
    caplog.set_level(logging.INFO)
    out = io.StringIO()
    assert main(["score", *data], context=ctx, out=out) == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=1 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
    )
    (folder / "scores.csv").write_text(out.getvalue(), encoding="utf-8")
    log = "".join(FORMAT.format(record) + "\n" for record in caplog.records)
    (folder / "scores.log").write_text(log, encoding="utf-8")
    caplog.clear()
    argv = ["rows", "--folder", str(folder), "--rows", str(store), *data]
    assert main([*argv, "--distance-threads", "3"], context=ctx, out=io.StringIO()) == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=3 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
    )
    caplog.clear()
    argv = ["panel", "--folder", str(folder), "--rows", str(store), *data]
    panel_ctx = dataclasses.replace(ctx, panel=FAST_PANEL)
    flags = ["--distance-threads", "2", "--forest-threads", "3"]
    assert main([*argv, *flags], context=panel_ctx, out=io.StringIO()) == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=2 block=2048 forest_threads=3 processes=1 parallel_attempts=1"
    )
    caplog.clear()
    assert main(["shared", "--folder", str(folder), *data], context=ctx, out=io.StringIO()) == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=1 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
    )
    caplog.clear()
    assert privacy(tmp_path, store)[0] == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=1 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
    )
    caplog.clear()
    assert privacy(tmp_path, store, flags=("--distance-threads", "2"))[0] == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=2 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
    )
    assert RUNTIME.get() == Runtime()


@pytest.mark.parametrize(
    "argv",
    [
        ["score"],
        ["rows", "--folder", "f", "--rows", "s"],
        ["shared", "--folder", "f"],
        ["panel", "--folder", "f", "--rows", "s"],
        ["privacy", "--rows", "s"],
    ],
)
@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_a_count_below_1_is_refused(argv: list[str], value: str, capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args([*argv, "--distance-threads", value])
    assert exited.value.code == 2
    assert f"argument --distance-threads: {REFUSALS[value]}" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_a_forest_count_below_1_is_refused(value: str, capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args(
            ["panel", "--folder", "f", "--rows", "s", "--forest-threads", value]
        )
    assert exited.value.code == 2
    assert f"argument --forest-threads: {REFUSALS[value]}" in capsys.readouterr().err


def test_panel_takes_the_forest_count():
    assert parser(None).parse_args(["panel", "--folder", "f", "--rows", "s"]).forest_threads == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["score"],
        ["rows", "--folder", "f", "--rows", "s"],
        ["shared", "--folder", "f"],
        ["privacy", "--rows", "s"],
    ],
)
def test_only_panel_takes_the_forest_count(argv: list[str], capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args([*argv, "--forest-threads", "2"])
    assert exited.value.code == 2
    assert "unrecognized arguments: --forest-threads" in capsys.readouterr().err


def test_a_command_without_the_flags_gets_the_defaults():
    assert from_args(argparse.Namespace()) == Runtime(distance_threads=1, forest_threads=1)
    assert from_args(argparse.Namespace(distance_threads=4)) == Runtime(distance_threads=4)
    assert from_args(argparse.Namespace(forest_threads=4)) == Runtime(forest_threads=4)


def test_running_holds_the_settings_for_its_block_only():
    with running(Runtime(distance_threads=5)):
        assert RUNTIME.get().distance_threads == 5
    assert RUNTIME.get() == Runtime()


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_a_process_count_below_1_is_refused(value: str, capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args(["privacy", "--rows", "s", "--processes", value])
    assert exited.value.code == 2
    assert f"argument --processes: {REFUSALS[value]}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["score"],
        ["rows", "--folder", "f", "--rows", "s"],
        ["shared", "--folder", "f"],
        ["panel", "--folder", "f", "--rows", "s"],
    ],
)
def test_only_privacy_takes_the_process_count(argv: list[str], capsys):
    assert parser(None).parse_args(["privacy", "--rows", "s"]).processes == 1
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args([*argv, "--processes", "2"])
    assert exited.value.code == 2
    assert "unrecognized arguments: --processes" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv", [["score"], ["launch", "e1-4"], ["supervise", "e1-4", "e1", "--runs-dir", "runs"]]
)
@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_an_attempt_count_below_1_is_refused(argv: list[str], value: str, capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args([*argv, "--parallel-attempts", value])
    assert exited.value.code == 2
    assert f"argument --parallel-attempts: {REFUSALS[value]}" in capsys.readouterr().err


def test_score_takes_the_attempt_count_and_launch_forwards_it_only_when_given():
    assert parser(None).parse_args(["score"]).parallel_attempts == 1
    assert parser(None).parse_args(["score", "--parallel-attempts", "4"]).parallel_attempts == 4
    launched = parser(None).parse_args(["launch", "e1-4"])
    assert launched.parallel_attempts is None
    assert from_args(launched) == Runtime()
    assert from_args(argparse.Namespace(parallel_attempts=3)) == Runtime(parallel_attempts=3)


@pytest.mark.parametrize(
    "argv",
    [
        ["rows", "--folder", "f", "--rows", "s"],
        ["shared", "--folder", "f"],
        ["panel", "--folder", "f", "--rows", "s"],
        ["privacy", "--rows", "s"],
    ],
)
def test_only_score_launch_and_supervise_take_the_attempt_count(argv: list[str], capsys):
    with pytest.raises(SystemExit) as exited:
        parser(None).parse_args([*argv, "--parallel-attempts", "2"])
    assert exited.value.code == 2
    assert "unrecognized arguments: --parallel-attempts" in capsys.readouterr().err


def test_score_logs_the_attempt_count(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(
        reference_module, "REFERENCE", {**reference_module.REFERENCE, "e1": REAL_ARM}
    )
    data = ["--data-dir", str(tmp_path / "data")]
    caplog.set_level(logging.INFO)
    argv = ["score", *data, "--parallel-attempts", "3"]
    assert main(argv, context=context(tmp_path), out=io.StringIO()) == 0
    assert (
        _runtime_line(caplog.messages)
        == "runtime distance_threads=1 block=2048 forest_threads=1 processes=1 parallel_attempts=3"
    )
