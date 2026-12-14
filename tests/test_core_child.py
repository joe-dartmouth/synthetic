"""`bko.core.child`: the environment a child gets, and the group a timeout kills.

The timeout tests run a real Python child that starts a sleeping grandchild, so they prove the
whole process group is killed, not only the child.
"""

from __future__ import annotations

import os
import re
import sys
import time

import pytest

from bko.core.child import (
    EVENT_FD,
    ChildError,
    ChildTimeoutError,
    Session,
    child_environment,
    run,
    thread_caps,
)


SPAWNER = """
import subprocess, sys, time
child = subprocess.Popen(["sleep", "60"])
print(f"grandchild {child.pid}", flush=True)
sys.stderr.write("err tail\\n")
sys.stderr.flush()
time.sleep(60)
"""
"""A script that starts a sleeping grandchild, names its pid, then outlives any short timeout."""

EVENTS = """
import json, os, sys
events = os.fdopen(int(os.environ["BKO_EVENT_FD"]), "w", buffering=1)
sys.stderr.write("x" * (1 << 20))
sys.stderr.flush()
events.write(json.dumps({"event": "ready", "fit_seconds": 1.5}) + "\\n")
for line in sys.stdin:
    events.write(json.dumps({"event": "echo", "got": json.loads(line)}) + "\\n")
"""
"""A child that writes 1 MB to stderr, then an event, then echoes each command."""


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


def test_the_environment_is_path_home_and_the_extra_variables_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("HOME", "/home/x")
    assert child_environment({"TZ": "UTC"}) == {"PATH": "/bin", "HOME": "/home/x", "TZ": "UTC"}


def test_thread_caps_set_every_library_to_the_count():
    assert set(thread_caps(8).values()) == {"8"}
    assert {"OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"} <= set(
        thread_caps(8)
    )


def test_a_timed_out_run_loses_its_whole_group(tmp_path):
    with pytest.raises(ChildTimeoutError) as raised:
        run([sys.executable, "-c", SPAWNER], env=child_environment({}), timeout=2.0)
    [pid] = re.findall(r"grandchild (\d+)", raised.value.stdout)
    assert _gone(int(pid)), f"grandchild {pid} outlived the timeout"
    assert raised.value.stderr == "err tail\n"
    assert raised.value.seconds == pytest.approx(2.0)


def test_a_session_past_its_timeout_loses_its_whole_group(tmp_path):
    log = tmp_path / "child.log"
    session = Session([sys.executable, "-c", SPAWNER], env=child_environment({}), log=log)
    with pytest.raises(ChildTimeoutError, match="no event within 2 s"):
        session.event(2.0)
    [pid] = re.findall(r"grandchild (\d+)", log.read_text(encoding="utf-8"))
    assert _gone(int(pid)), f"grandchild {pid} outlived the timeout"


def test_an_event_after_a_megabyte_of_stderr_arrives_intact(tmp_path):
    log = tmp_path / "child.log"
    with Session([sys.executable, "-c", EVENTS], env=child_environment({}), log=log) as session:
        assert session.event(30.0) == {"event": "ready", "fit_seconds": 1.5}
        session.send({"draw": 3, "out": "a.csv"})
        assert session.event(30.0) == {"event": "echo", "got": {"draw": 3, "out": "a.csv"}}
        assert session.close(30.0) == 0
    assert log.stat().st_size == 1 << 20


def test_the_child_gets_its_event_descriptor_and_nothing_of_ours(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    script = (
        "import json, os\n"
        "events = os.fdopen(int(os.environ['BKO_EVENT_FD']), 'w')\n"
        "events.write(json.dumps(dict(os.environ)) + '\\n')\n"
    )
    env = child_environment({"TZ": "UTC"})
    with Session([sys.executable, "-c", script], env=env, log=tmp_path / "l") as session:
        seen = session.event(30.0)
    assert "ANTHROPIC_API_KEY" not in seen
    assert seen["TZ"] == "UTC"
    assert int(str(seen[EVENT_FD])) > 2


def test_a_malformed_event_or_an_ended_stream_is_a_child_error(tmp_path):
    script = "import os\nos.write(int(os.environ['BKO_EVENT_FD']), b'[1]\\n')\n"
    with (
        Session([sys.executable, "-c", script], env={}, log=tmp_path / "a") as session,
        pytest.raises(ChildError, match="malformed event"),
    ):
        session.event(30.0)
    script = "import sys\nsys.stderr.write('boom\\n')\nsys.exit(4)\n"
    with (
        Session([sys.executable, "-c", script], env={}, log=tmp_path / "b") as session,
        pytest.raises(ChildError, match=r"ended, exit status 4\n.*\nboom"),
    ):
        session.event(30.0)


def test_close_past_its_timeout_kills_the_group(tmp_path):
    log = tmp_path / "child.log"
    session = Session([sys.executable, "-c", SPAWNER], env={}, log=log)
    with pytest.raises(ChildTimeoutError, match="did not exit within 1 s"):
        session.close(1.0)
    [pid] = re.findall(r"grandchild (\d+)", log.read_text(encoding="utf-8"))
    assert _gone(int(pid))
