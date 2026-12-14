"""`bko.core.child`: the environment a child gets, and the group a timeout kills.

The timeout tests run a real Python child that starts a sleeping grandchild, so they prove the
whole process group is killed, not only the child.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bko.core.child import (
    EVENT_FD,
    ChildError,
    ChildTimeoutError,
    Session,
    child_environment,
    exit_status,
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


def _grandchild(text: str) -> int:
    """The grandchild pid `SPAWNER` names in `text`, failing clearly when it names none."""
    found = re.findall(r"grandchild (\d+)", text)
    assert found, f"the child named no grandchild in {text!r}"
    return int(found[0])


def _named(log: Path, seconds: float = 30.0) -> int:
    """The grandchild pid once `SPAWNER` has written it to `log`, waiting at most `seconds`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        text = log.read_text(encoding="utf-8") if log.exists() else ""
        if re.search(r"grandchild \d+\n", text):
            return _grandchild(text)
        time.sleep(0.05)
    return _grandchild(log.read_text(encoding="utf-8") if log.exists() else "")


def test_a_timed_out_run_loses_its_whole_group(tmp_path):
    with pytest.raises(ChildTimeoutError) as raised:
        run([sys.executable, "-c", SPAWNER], env=child_environment({}), timeout=5.0)
    pid = _grandchild(raised.value.stdout)
    assert _gone(pid), f"grandchild {pid} outlived the timeout"
    assert raised.value.stderr == "err tail\n"
    assert raised.value.seconds == pytest.approx(5.0)


def test_a_finished_run_returns_its_status_and_output():
    script = "import sys\nprint('out')\nsys.stderr.write('err')\nsys.exit(3)\n"
    done = run([sys.executable, "-c", script], env=child_environment({}), timeout=30.0)
    assert (done.returncode, done.stdout, done.stderr) == (3, "out\n", "err")


def test_a_run_stopped_by_an_interrupt_loses_its_whole_group(tmp_path, monkeypatch):
    pid_file = tmp_path / "pid"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    original = subprocess.Popen.communicate
    calls = []

    def interrupted(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            end = time.monotonic() + 30
            while not pid_file.exists() and time.monotonic() < end:
                time.sleep(0.05)
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run([sys.executable, "-c", script], env=child_environment({}), timeout=60.0)
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _gone(pid), f"grandchild {pid} outlived the interrupt"


def test_a_session_past_its_timeout_loses_its_whole_group(tmp_path):
    log = tmp_path / "child.log"
    session = Session([sys.executable, "-c", SPAWNER], env=child_environment({}), log=log)
    pid = _named(log)
    with pytest.raises(ChildTimeoutError, match="no event within 1 s"):
        session.event(1.0)
    assert _gone(pid), f"grandchild {pid} outlived the timeout"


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
    pid = _named(log)
    with pytest.raises(ChildTimeoutError, match="did not exit within 1 s"):
        session.close(1.0)
    assert _gone(pid)


ORPHANING = """
import json, os, subprocess
child = subprocess.Popen(["sleep", "60"])
events = os.fdopen(int(os.environ["BKO_EVENT_FD"]), "w")
events.write(json.dumps({"event": "ready", "grandchild": child.pid}) + "\\n")
"""
"""A child that starts a sleeping grandchild, names it in an event, and exits at once."""


def test_kill_after_a_clean_close_still_kills_the_group(tmp_path):
    session = Session([sys.executable, "-c", ORPHANING], env={}, log=tmp_path / "l")
    pid = int(str(session.event(30.0)["grandchild"]))
    assert session.close(30.0) == 0
    assert _alive(pid)
    session.kill()
    assert _gone(pid), f"grandchild {pid} outlived the session"


def test_two_events_in_one_read_come_back_in_order(tmp_path):
    script = "import os\nos.write(int(os.environ['BKO_EVENT_FD']), b'{\"a\": 1}\\n{\"a\": 2}\\n')\n"
    with Session([sys.executable, "-c", script], env={}, log=tmp_path / "l") as session:
        assert [session.event(30.0), session.event(30.0)] == [{"a": 1}, {"a": 2}]
        assert session.close(30.0) == 0


def test_a_partial_event_line_is_a_timeout(tmp_path):
    script = (
        "import os, time\nos.write(int(os.environ['BKO_EVENT_FD']), b'{\"a\"')\ntime.sleep(60)\n"
    )
    with (
        Session([sys.executable, "-c", script], env={}, log=tmp_path / "l") as session,
        pytest.raises(ChildTimeoutError, match="no event within 1 s"),
    ):
        session.event(1.0)


def test_close_returns_a_non_zero_exit_status(tmp_path):
    with Session([sys.executable, "-c", "raise SystemExit(5)"], env={}, log=tmp_path / "l") as s:
        assert s.close(30.0) == 5


def test_a_send_to_a_child_that_has_exited_is_a_child_error(tmp_path):
    with Session([sys.executable, "-c", "pass"], env={}, log=tmp_path / "l") as session:
        session.close(30.0)
        with pytest.raises(ChildError, match="stopped reading commands"):
            session.send({"draw": 1})


def test_an_event_after_close_is_a_child_error_not_a_timeout(tmp_path):
    with Session([sys.executable, "-c", "pass"], env={}, log=tmp_path / "l") as session:
        session.close(30.0)
        with pytest.raises(ChildError, match="event stream is closed") as raised:
            session.event(30.0)
    assert not isinstance(raised.value, ChildTimeoutError)


def test_a_child_killed_by_a_signal_is_named_by_it(tmp_path):
    script = "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n"
    with (
        Session([sys.executable, "-c", script], env={}, log=tmp_path / "l") as session,
        pytest.raises(ChildError, match=r"ended, signal SIGTERM \(exit status -15\)"),
    ):
        session.event(30.0)
    assert exit_status(-9) == "signal SIGKILL (exit status -9)"
    assert exit_status(0) == "exit status 0"
    assert exit_status(None) == "no exit status yet"


def test_a_deeply_nested_event_is_malformed_not_a_crash(tmp_path):
    script = (
        "import os\n"
        "os.write(int(os.environ['BKO_EVENT_FD']), b'[' * 100000 + b']' * 100000 + b'\\n')\n"
    )
    with (
        Session([sys.executable, "-c", script], env={}, log=tmp_path / "l") as session,
        pytest.raises(ChildError, match="malformed event"),
    ):
        session.event(30.0)
