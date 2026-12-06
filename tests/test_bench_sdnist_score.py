"""`bench/sdnist/score.py`'s own logic, loaded by path with SDNist's report stubbed.

The script imports the standard library alone, so the gate can load it; the real SDNist run is
`make sdnist-test`'s (ADR `tooling/benchmark-tools-outside-the-lock`).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import types
from pathlib import Path

import pytest

from bko.evaluate.bench_runner import TIMEOUT_SECONDS


SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "sdnist" / "score.py"


def _script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("sdnist_score", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = _script()


def test_leaves_walks_objects_only_and_skips_arrays_and_booleans():
    report = {
        "a": {"b": 1, "c": 0.5, "d": [1, 2], "e": True, "f": "text", "g": None},
        "h": [{"i": 3}],
        "j": 2,
    }
    assert score.leaves(report) == {"a.b": 1, "a.c": 0.5, "j": 2}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_leaves_refuses_a_non_finite_or_overflowing_number(value):
    with pytest.raises(ValueError, match="not a finite number"):
        score.leaves({"a": {"b": value}})


def test_leaves_refuses_a_dotted_path_that_collides():
    with pytest.raises(ValueError, match="two leaves at a"):
        score.leaves({"a.b": 1, "a": {"b": 2}})


def _args(tmp_path: Path) -> list[str]:
    root = tmp_path / "root"
    return ["--data", "d.csv", "--target", "MA", "--data-root", str(root), "--out", "o.json"]


def _main(tmp_path: Path, monkeypatch, found: object) -> tuple[int, Path]:
    def stubbed(data, target, data_root):
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(score, "report", stubbed)
    out = tmp_path / "o.json"
    argv = _args(tmp_path)
    argv[argv.index("--out") + 1] = str(out)
    return score.main(argv), out


def test_main_writes_the_sorted_leaves_and_exits_0(tmp_path, monkeypatch):
    code, out = _main(tmp_path, monkeypatch, {"z": 1, "a": {"b": 0.25}})
    assert code == 0
    assert out.read_text(encoding="utf-8") == json.dumps({"a.b": 0.25, "z": 1}) + "\n"


@pytest.mark.parametrize(
    "found",
    [
        {},
        {"a": [1, 2], "b": "text", "c": True},
        {"a": float("nan")},
        {"a": 10**400},
        {"a.b": 1, "a": {"b": 2}},
        ValueError("sdnist.report exited 1"),
    ],
    ids=["empty", "no-number", "nan", "overflow", "collision", "report-failed"],
)
def test_main_exits_1_without_writing(tmp_path, monkeypatch, capsys, found):
    code, out = _main(tmp_path, monkeypatch, found)
    assert code == 1
    assert not out.exists()
    assert capsys.readouterr().err


def test_the_report_runs_under_an_allowlisted_environment_and_a_shorter_timeout(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    seen = {}

    def fake(argv, **kwargs):
        seen.update(kwargs)
        reports = Path(kwargs["cwd"]) / "reports" / "x"
        reports.mkdir(parents=True)
        (reports / "report.json").write_text('{"a": 1}', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(score.subprocess, "run", fake)
    assert score.report(Path("d.csv"), "MA", tmp_path) == {"a": 1}
    assert "ANTHROPIC_API_KEY" not in seen["env"]
    assert set(seen["env"]) <= {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "BROWSER"}
    assert seen["env"]["BROWSER"] == "true"
    assert seen["env"]["PATH"] == "/bin"
    assert seen["timeout"] < TIMEOUT_SECONDS


def test_a_report_that_runs_too_long_exits_1(tmp_path, monkeypatch, capsys):
    def fake(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(score.subprocess, "run", fake)
    argv = _args(tmp_path)
    argv[argv.index("--out") + 1] = str(tmp_path / "o.json")
    assert score.main(argv) == 1
    assert "longer than" in capsys.readouterr().err
