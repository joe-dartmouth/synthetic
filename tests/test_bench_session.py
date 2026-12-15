"""`bench/common/session.py`: one fit, then a `drawn` event per draw command, on a private stream.

The module runs inside each tool's own environment and imports nothing of `bko`, so each test
loads it by path in a real child that `bko.core.child.Session` drives.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bko.core.child import ChildError, Session, child_environment
from tests._corpus import REPO_ROOT


SESSION = REPO_ROOT / "bench" / "common" / "session.py"

TOOL = """
import importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("session", sys.argv[1])
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)


def fit():
    print("fitting, as upstream code prints")
    sys.stdout.flush()


def draw(n, out):
    print(f"drawing {n}")
    Path(out).write_text("a,b\\n" + "".join(f"{i},{2 * i}\\n" for i in range(n)), encoding="utf-8")


sys.exit(session.serve(fit, draw))
"""
"""A tool that prints from its fit and its draws, and writes `n` rows of two columns per draw."""


def _tool(tmp_path: Path) -> Session:
    argv = [sys.executable, "-c", TOOL, str(SESSION)]
    return Session(argv, env=child_environment({}), log=tmp_path / "tool.log")


def test_the_session_is_ready_after_the_fit_then_answers_each_draw(tmp_path):
    with _tool(tmp_path) as session:
        ready = session.event(60.0)
        assert ready["event"] == "ready"
        seconds = ready["fit_seconds"]
        assert isinstance(seconds, float)
        assert seconds >= 0
        for n in (3, 0):
            out = tmp_path / f"draw-{n}.csv"
            session.send({"draw": n, "out": str(out)})
            drawn = session.event(60.0)
            sha256 = hashlib.sha256(out.read_bytes()).hexdigest()
            assert drawn == {"event": "drawn", "rows": n, "sha256": sha256}
        assert session.close(60.0) == 0


def test_the_session_exits_0_at_the_end_of_its_commands(tmp_path):
    with _tool(tmp_path) as session:
        session.event(60.0)
        assert session.close(60.0) == 0


def _raw(tmp_path: Path, script: str, commands: str) -> tuple[int, str, list[dict[str, object]]]:
    """Run `script` as a tool on a raw pipe with `commands` on stdin; its status, stderr, events."""
    read, write = os.pipe()
    with subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script, str(SESSION)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**child_environment({}), "BKO_EVENT_FD": str(write)},
        pass_fds=(write,),
        text=True,
        cwd=tmp_path,
    ) as process:
        os.close(write)
        _, stderr = process.communicate(commands, timeout=60)
    with os.fdopen(read, encoding="utf-8") as events:
        return process.returncode, stderr, [json.loads(line) for line in events]


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("not json", "not a JSON object"),
        ('{"draw": -1, "out": "x.csv"}', "not a draw request"),
        ('{"draw": 2}', "not a draw request"),
        ('{"draw": true, "out": "x"}', "not a draw request"),
        ("[]", "not a JSON object"),
    ],
)
def test_a_malformed_command_exits_2_and_says_why(tmp_path, command, reason):
    code, stderr, events = _raw(tmp_path, TOOL, command + "\n")
    assert code == 2
    assert [event["event"] for event in events] == ["ready"]
    assert f"session: malformed command ({reason}): {command[:200]!r}" in stderr


def test_blank_lines_between_commands_are_skipped(tmp_path):
    command = json.dumps({"draw": 1, "out": str(tmp_path / "one.csv")})
    code, _, events = _raw(tmp_path, TOOL, f"\n{command}\n\n   \n")
    assert code == 0
    assert [event["event"] for event in events] == ["ready", "drawn"]


@pytest.mark.parametrize(
    "given",
    [
        {"a": [7]},
        {"a": {"in": 7}},
        {"a": {"in": ["7"]}},
        {"a": {"range": [1]}},
        {"a": {"range": [1, "2"]}},
        {"a": {"in": [7], "range": [1, 2]}},
        {"a": {"between": [1, 2]}},
        {"a": {"in": [True]}},
    ],
)
def test_a_given_of_the_wrong_shape_exits_2(tmp_path, given):
    command = json.dumps({"draw": 1, "out": str(tmp_path / "g.csv"), "given": given})
    code, stderr, events = _raw(tmp_path, GIVEN, command + "\n")
    assert code == 2
    assert [event["event"] for event in events] == ["ready"]
    assert "session: malformed command (its given is not" in stderr


def test_a_given_to_a_tool_that_cannot_condition_says_so(tmp_path):
    command = json.dumps({"draw": 1, "out": str(tmp_path / "g.csv"), "given": {"a": {"in": [7]}}})
    code, stderr, _ = _raw(tmp_path, TOOL, command + "\n")
    assert code == 2
    assert "session: malformed command (this tool takes no given)" in stderr


def test_prints_from_the_fit_never_reach_the_event_stream(tmp_path):
    with _tool(tmp_path) as session:
        assert session.event(60.0)["event"] == "ready"
        session.send({"draw": 1, "out": str(tmp_path / "one.csv")})
        assert session.event(60.0)["event"] == "drawn"
        assert session.close(60.0) == 0
    log = (tmp_path / "tool.log").read_text(encoding="utf-8")
    assert "fitting, as upstream code prints\n" in log
    assert "drawing 1\n" in log


def test_the_tools_stdout_goes_to_its_stderr(tmp_path):
    read, write = os.pipe()
    command = json.dumps({"draw": 1, "out": str(tmp_path / "one.csv")}) + "\n"
    with subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", TOOL, str(SESSION)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**child_environment({}), "BKO_EVENT_FD": str(write)},
        pass_fds=(write,),
        text=True,
    ) as process:
        os.close(write)
        stdout, stderr = process.communicate(command, timeout=60)
    with os.fdopen(read, encoding="utf-8") as events:
        kinds = [json.loads(line)["event"] for line in events]
    assert (process.returncode, stdout, kinds) == (0, "", ["ready", "drawn"])
    assert stderr == "fitting, as upstream code prints\ndrawing 1\n"


GIVEN = TOOL.replace(
    "sys.exit(session.serve(fit, draw))",
    """
def draw_given(n, out, given):
    Path(out).write_text("a\\n" + "".join(f"{given['a']['in'][0]}\\n" for _ in range(n)))


sys.exit(session.serve(fit, draw, draw_given=draw_given))
""",
)
"""The tool, able to condition: each row holds the first code its command's `given` names."""


def test_a_command_with_given_reaches_the_conditional_draw_and_none_without_it_exits_2(tmp_path):
    argv = [sys.executable, "-c", GIVEN, str(SESSION)]
    with Session(argv, env=child_environment({}), log=tmp_path / "given.log") as session:
        session.event(60.0)
        out = tmp_path / "given.csv"
        session.send({"draw": 2, "out": str(out), "given": {"a": {"in": [7]}}})
        assert session.event(60.0)["rows"] == 2
        assert out.read_text(encoding="utf-8") == "a\n7\n7\n"
    with _tool(tmp_path) as session:
        session.event(60.0)
        session.send({"draw": 2, "out": str(out), "given": {"a": {"in": [7]}}})
        with pytest.raises(ChildError, match="exit status 2"):
            session.event(60.0)


DROPPING = TOOL.replace(
    "sys.exit(session.serve(fit, draw))",
    """
def dropping(n, out):
    Path(out).write_text("a\\n" + "".join(f"{i}\\n" for i in range(n - 1)), encoding="utf-8")
    return 1


sys.exit(session.serve(fit, dropping))
""",
)
"""The tool, dropping one row of each draw and returning the count it dropped."""


def test_a_draw_that_returns_its_dropped_count_reports_it_in_the_drawn_event(tmp_path):
    argv = [sys.executable, "-c", DROPPING, str(SESSION)]
    with Session(argv, env=child_environment({}), log=tmp_path / "dropping.log") as session:
        session.event(60.0)
        out = tmp_path / "dropping.csv"
        session.send({"draw": 3, "out": str(out)})
        drawn = session.event(60.0)
        sha256 = hashlib.sha256(out.read_bytes()).hexdigest()
        assert drawn == {"event": "drawn", "rows": 2, "sha256": sha256, "dropped": 1}


def test_a_dropped_count_of_0_is_reported_as_0(tmp_path):
    script = DROPPING.replace("range(n - 1)", "range(n)").replace("return 1", "return 0")
    argv = [sys.executable, "-c", script, str(SESSION)]
    with Session(argv, env=child_environment({}), log=tmp_path / "none.log") as session:
        session.event(60.0)
        session.send({"draw": 2, "out": str(tmp_path / "none.csv")})
        assert session.event(60.0)["dropped"] == 0


def test_a_line_the_tool_prints_reaches_its_log_before_the_next_event(tmp_path):
    """The tool's draw prints with no flush of its own; the line is in the log at its event."""
    with _tool(tmp_path) as session:
        session.event(60.0)
        session.send({"draw": 1, "out": str(tmp_path / "one.csv")})
        session.event(60.0)
        assert "drawing 1\n" in (tmp_path / "tool.log").read_text(encoding="utf-8")
