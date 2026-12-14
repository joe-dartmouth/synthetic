"""The shared bench script runner: its environment, its timeout and the group it stops.

The timeout test runs a real Python child that starts a sleeping grandchild, so it proves the
whole process group is killed, not only the script.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import bko.core.child as child_module
import bko.evaluate.bench_runner as runner_module
from bko.evaluate.bench_runner import (
    TAIL,
    TIMEOUT_SECONDS,
    ScriptTimeoutError,
    run_script,
    scored,
)
from bko.evaluate.errors import EvaluationError


SPAWNER = """
import subprocess, sys, time
child = subprocess.Popen(["sleep", "60"])
for n in range(30):
    print(f"out {n}")
print(f"grandchild {child.pid}", flush=True)
sys.stderr.write("err tail\\n")
sys.stderr.flush()
time.sleep(60)
"""
"""A script that starts a sleeping grandchild, names its pid, then outlives any short timeout."""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone(pid: int, seconds: float = 10.0) -> bool:
    """Whether `pid` is gone within `seconds`; init reaps a killed orphan shortly after."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_a_timed_out_script_loses_its_whole_group_and_names_its_tail():
    with pytest.raises(ScriptTimeoutError, match="the Tool script ran longer than 2 s") as raised:
        run_script([sys.executable, "-c", SPAWNER], tool="Tool", timeout=2.0)
    assert raised.value.exit_code == 2
    message = str(raised.value)
    [pid] = re.findall(r"grandchild (\d+)", message)
    assert _gone(int(pid)), f"grandchild {pid} outlived the timeout"
    assert "out 29\n" in message
    assert "out 10\n" not in message
    assert "out 11\n" in message
    assert "err tail" in message


class FakePopen:
    """Stands in for `subprocess.Popen`: records its keywords, then finishes at once."""

    seen: dict[str, Any]

    def __init__(self, argv, **kwargs) -> None:
        FakePopen.seen = {"argv": argv, **kwargs}
        self.pid, self.returncode = -1, 0

    def __enter__(self) -> FakePopen:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        FakePopen.seen.setdefault("timeouts", []).append(timeout)
        return "", ""


class HangingPopen(FakePopen):
    """A `FakePopen` whose first wait times out, its group already gone when it is killed."""

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        FakePopen.seen.setdefault("timeouts", []).append(timeout)
        if len(FakePopen.seen["timeouts"]) == 1:
            raise subprocess.TimeoutExpired(FakePopen.seen["argv"], timeout or 0.0)
        return "so far\n", ""


def test_the_script_gets_no_credential_a_new_session_and_a_timeout(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("HOME", "/home/x")
    monkeypatch.setattr(runner_module.subprocess, "Popen", FakePopen)
    done = run_script(["python"], tool="Tool")
    assert done.returncode == 0
    seen = FakePopen.seen
    assert seen["env"] == {
        "PATH": "/bin",
        "HOME": "/home/x",
        "TZ": "UTC",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    assert seen["start_new_session"] is True
    assert seen["stdin"] == subprocess.DEVNULL
    assert seen["timeouts"] == [TIMEOUT_SECONDS]


def test_a_hanging_script_is_stopped_with_its_output_so_far(monkeypatch):
    monkeypatch.setattr(runner_module.subprocess, "Popen", HangingPopen)
    killed = []
    monkeypatch.setattr(child_module.os, "killpg", lambda *args: killed.append(args))
    with pytest.raises(ScriptTimeoutError, match="longer than 3600 s") as raised:
        run_script(["python"], tool="Tool")
    assert killed == [(-1, signal.SIGKILL)]
    assert raised.value.stdout == "so far\n"


def _done(code: int = 0, stdout: str = "", stderr: str = ""):
    def runner(argv):
        return subprocess.CompletedProcess(list(argv), code, stdout, stderr)

    return runner


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def test_a_timeout_through_scored_names_where_and_the_tail(tmp_path):
    lines = "".join(f"line {n}\n" for n in range(TAIL + 5))

    def runner(argv):
        raise ScriptTimeoutError("Tool", 5.0, lines, "boom\n")

    with pytest.raises(EvaluationError, match="longer than 5 s on arm/3") as raised:
        scored(runner, ["x"], tmp_path / "o", tool="Tool", where="arm/3", valid=_number)
    message = str(raised.value)
    assert "line 4\n" not in message
    assert "line 5\n" in message
    assert message.endswith("stderr:\nboom")


def test_scored_reads_a_map_and_refuses_an_empty_one_when_asked(tmp_path):
    out = tmp_path / "o.json"
    out.write_text(json.dumps({"a": 1, "b": 0.5}), encoding="utf-8")
    found = scored(_done(), ["x"], out, tool="Tool", where="w", valid=_number)
    assert found == {"a": 1, "b": 0.5}
    out.write_text("{}", encoding="utf-8")
    assert scored(_done(), ["x"], out, tool="Tool", where="w", valid=_number) == {}
    with pytest.raises(EvaluationError, match="not names to numbers"):
        scored(_done(), ["x"], out, tool="Tool", where="w", valid=_number, allow_empty=False)


def test_scored_names_a_non_zero_exit_with_the_tail(tmp_path):
    runner = _done(code=3, stdout="o\n", stderr="e1\ne2\n")
    with pytest.raises(EvaluationError, match="the Tool script exited 3 on w") as raised:
        scored(runner, ["x"], tmp_path / "o", tool="Tool", where="w", valid=_number)
    assert str(raised.value).endswith("stdout:\no\nstderr:\ne1\ne2")


def test_the_bench_dir_is_under_the_checkout():
    root = Path(__file__).resolve().parents[1]
    assert runner_module.bench_dir("sdnist") == root / "bench" / "sdnist"
