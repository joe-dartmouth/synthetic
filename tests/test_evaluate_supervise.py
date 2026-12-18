"""`python -m bko.evaluate supervise`: the stops it resumes, where, how fast, at which in-flight."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest

from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import Context, main
from bko.evaluate.arguments import parser
from bko.evaluate.launch import REHEARSAL, score_command
from bko.evaluate.supervise import Outcome, backoff, outcome, run_segment, supervise
from bko.generate.calls import ask
from bko.generate.flight import IN_FLIGHT
from bko.generate.log import CallLog
from bko.generate.messages import SETTINGS, Call, Level, Reply, Settings
from bko.generate.replay import Resume
from tests._fusion_fixtures import young
from tests._generate_fixtures import GUIDANCE, ScriptedSend, reply


type End = Mapping[str, object] | None
"""A scripted segment's `end` line fields; None for a killed child that wrote no `end` line."""

COMPLETE: Final = {"status": "complete", "stop": None, "retryable": False, "rate_limited": False}
IDLE: Final = {"status": "failed", "stop": "idle", "retryable": True, "rate_limited": False}
API: Final = {"status": "failed", "stop": None, "retryable": True, "rate_limited": False}
LIMITED: Final = {**IDLE, "rate_limited": True}
DETERMINISTIC: Final = {"status": "failed", "stop": None, "retryable": False, "rate_limited": False}
CEILING: Final = {"status": "failed", "stop": "ceiling", "retryable": False, "rate_limited": False}
PROJECTION: Final = {**CEILING, "stop": "projection"}
INTERRUPTED: Final = {**DETERMINISTIC, "status": "interrupted"}
KILLED: Final = None
CRASHED: Final = "crashed"
"""A segment that exits on its own, code 1, with no `end` line: a crash, not a kill."""
ABSENT: Final = "absent"
"""A segment that exits before it makes its call log."""

CEILING_PLACEHOLDER: Final = " --ceiling <USD above projected_usd>"
"""The end of a spend stop's resume hint, which the operator fills in."""

EXIT: Final = {"complete": 0, "failed": 2, "interrupted": 130}
"""The exit code each scripted status returns; a killed child returns -9."""


def _arg(command: Sequence[str], flag: str) -> str | None:
    """The value after `flag` in `command`, or None when it is absent."""
    return command[command.index(flag) + 1] if flag in command else None


class Segments:
    """A fake segment runner: each run writes its scripted `end` line into the command's `--log`.

    Attributes:
        commands: Every command run, in order.
    """

    def __init__(self, *ends: End | str, settings: Settings = SETTINGS) -> None:
        """Script one segment per end, in order, each log made with `settings`."""
        self.commands: list[tuple[str, ...]] = []
        self._ends = list(ends)
        self._settings = settings

    def __call__(
        self, command: Sequence[str], out: Path, err: Path, started: Callable[[int], None]
    ) -> int:
        """Write the next end into the call log, beside `out` and `err`; return its exit code.

        It reports this process as the child, so a forwarded signal reaches the supervisor's own
        handler.
        """
        self.commands.append(tuple(command))
        started(os.getpid())
        assert out.parent == err.parent
        end = self._ends.pop(0)
        if end == ABSENT:
            return 2
        log = Path(str(_arg(command, "--log")))
        assert log.parent == out.parent
        with CallLog(log, self._settings, frame="uci"):
            pass
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        if end is None or end == CRASHED:
            lines.pop()
        else:
            assert isinstance(end, Mapping)
            lines[-1].update(end)
        log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        if end == CRASHED:
            return 1
        return -9 if end is None else EXIT[str(lines[-1]["status"])]

    @property
    def folders(self) -> list[str]:
        """Each segment's folder name."""
        return [Path(str(_arg(command, "--log"))).parent.name for command in self.commands]

    @property
    def in_flight(self) -> list[str | None]:
        """Each segment's `--in-flight`, or None."""
        return [_arg(command, "--in-flight") for command in self.commands]


def _supervise(  # ruff: ignore[too-many-arguments]  (each a run setting a test varies)
    tmp_path: Path,
    segments: Segments,
    *,
    retries: int = 5,
    in_flight: int | None = None,
    power: bool | None = False,
    rehearse: bool = False,
    run_id: str = "e1-4",
    platform: str = "darwin",
    holdouts: int | None = None,
    data_dir: Path | None = None,
    parallel_attempts: int | None = None,
) -> tuple[int, list[float]]:
    """Supervise `run_id` under `tmp_path` through `segments`; return its code and its waits."""
    folder = tmp_path / run_id / REHEARSAL if rehearse else tmp_path / run_id
    folder.mkdir(parents=True)
    waits: list[float] = []
    code = supervise(
        run_id,
        "e1",
        root=tmp_path,
        data_dir=data_dir,
        rehearse=rehearse,
        in_flight=in_flight,
        parallel_attempts=parallel_attempts,
        retries=retries,
        segment=segments,
        sleep=waits.append,
        power=lambda: power,
        platform=platform,
        now=lambda: NOW,
        settings=SETTINGS,
        holdouts=holdouts,
    )
    return code, waits


NOW: Final = datetime(2026, 10, 27, 12, 0, tzinfo=UTC)
"""The clock the scripted supervisor reads."""

STAMPED: Final = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ (supervise .*)")
"""A supervisor's `launch.log` line: a UTC time, then the line."""


def _no_backoff(seconds: float) -> None:
    """A backoff the test expects never to wait."""
    msg = f"backed off {seconds} s"
    raise AssertionError(msg)


def _record(tmp_path: Path, run_id: str = "e1-4") -> list[str]:
    """The run's `supervise` lines in its `launch.log`, each without its time."""
    text = (tmp_path / run_id / "launch.log").read_text(encoding="utf-8")
    return [found[1] for line in text.splitlines() if (found := STAMPED.fullmatch(line))]


def _lines(tmp_path: Path, run_id: str = "e1-4") -> list[str]:
    """The run's `supervise` lines that hold a segment's outcome."""
    return [line for line in _record(tmp_path, run_id) if " folder=" in line]


def test_supervise_resumes_an_idle_stop_into_resume_1(tmp_path):
    segments = Segments(IDLE, COMPLETE)
    code, _ = _supervise(tmp_path, segments)
    assert code == 0
    assert segments.folders == ["e1-4", "e1-4-resume-1"]
    first, second = segments.commands
    assert _arg(first, "--resume") is None
    assert _arg(second, "--resume") == str(tmp_path / "e1-4" / "calls.jsonl")
    assert second[second.index("score") + 1] == "e1"
    resumed = tmp_path / "e1-4-resume-1"
    assert _arg(first, "--fills") == str(tmp_path / "e1-4" / "fills.jsonl")
    assert _arg(second, "--fills") == str(resumed / "fills.jsonl")
    assert {"scores.csv", "scores.log", "launch.log"} <= {path.name for path in resumed.iterdir()}
    assert "segment=1 of=e1-4" in (resumed / "launch.log").read_text(encoding="utf-8")
    assert _lines(tmp_path) == [
        (
            f"supervise segment=0 folder={tmp_path / 'e1-4'} code=2 status=failed stop=idle "
            "retryable=true rate_limited=false reason=retryable backoff_s=60"
        ),
        (
            f"supervise segment=1 folder={resumed} code=0 status=complete stop=none "
            "retryable=false rate_limited=false reason=complete"
        ),
    ]


def test_every_supervise_line_is_timed_and_pinned(tmp_path):
    _supervise(tmp_path, Segments(LIMITED, COMPLETE), in_flight=4, platform="linux")
    pid, first, resumed = os.getpid(), tmp_path / "e1-4", tmp_path / "e1-4-resume-1"
    stamp = "2026-10-27T12:00:00Z"
    lines = (first / "launch.log").read_text(encoding="utf-8").splitlines()
    assert lines == [
        f"{stamp} supervise pid={pid}",
        f"{stamp} supervise segment=0 child_pid={pid}",
        (
            f"{stamp} supervise segment=0 folder={first} code=2 status=failed stop=idle "
            "retryable=true rate_limited=true reason=retryable backoff_s=60"
        ),
        f"{stamp} supervise next=e1-4-resume-1 in_flight=2 watch=tail -f {resumed}/scores.log",
        f"{stamp} supervise segment=1 child_pid={pid}",
        (
            f"{stamp} supervise segment=1 folder={resumed} code=0 status=complete stop=none "
            "retryable=false rate_limited=false reason=complete"
        ),
        f"{stamp} supervise done segments=2 last=e1-4-resume-1 outcome=complete exit=0",
    ]
    assert (resumed / "launch.log").read_text(encoding="utf-8").splitlines()[0] == (
        f"launched {stamp} run=e1 segment=1 of=e1-4 resume={first / 'calls.jsonl'}"
    )


@pytest.mark.parametrize(
    ("platform", "awake", "power"),
    [("darwin", ("caffeinate", "-i", "-s"), "mains"), ("linux", (), "unchecked")],
)
def test_each_segment_is_kept_awake_on_macos(tmp_path, platform, awake, power):
    segments = Segments(IDLE, COMPLETE)
    _supervise(tmp_path, segments, platform=platform, power=None if power == "unchecked" else False)
    for command in segments.commands:
        assert command[: len(awake)] == awake
        assert command[len(awake) : len(awake) + 4] == (
            sys.executable,
            "-m",
            "bko.evaluate",
            "score",
        )
    resumed = (tmp_path / "e1-4-resume-1" / "launch.log").read_text(encoding="utf-8").splitlines()
    assert resumed[1:] == [
        f"power={power}",
        f"awake={'caffeinate' if awake else 'none'}",
        f"command={shlex.join(segments.commands[1])}",
    ]


def test_supervise_resumes_an_api_failure(tmp_path):
    segments = Segments(API, COMPLETE)
    assert _supervise(tmp_path, segments)[0] == 0
    assert segments.folders == ["e1-4", "e1-4-resume-1"]


def test_supervise_halves_in_flight_after_rate_limits(tmp_path):
    segments = Segments(
        LIMITED, {**API, "rate_limited": True}, IDLE, LIMITED, LIMITED, LIMITED, COMPLETE
    )
    assert _supervise(tmp_path, segments, in_flight=16, retries=6)[0] == 0
    assert segments.in_flight == ["16", "8", "4", "4", "2", "1", "1"]


def test_each_resume_continues_the_segment_before_it(tmp_path):
    segments = Segments(IDLE, API, KILLED, COMPLETE)
    assert _supervise(tmp_path, segments)[0] == 0
    sources = [_arg(command, "--resume") for command in segments.commands]
    folders = ["e1-4", "e1-4-resume-1", "e1-4-resume-2"]
    assert sources == [None, *(str(tmp_path / folder / "calls.jsonl") for folder in folders)]


def test_supervise_halves_the_default_in_flight_when_none_was_given(tmp_path):
    segments = Segments(IDLE, LIMITED, COMPLETE)
    _supervise(tmp_path, segments)
    assert segments.in_flight == [None, None, str(IN_FLIGHT // 2)]


def test_supervise_resumes_a_killed_segment(tmp_path):
    segments = Segments(KILLED, COMPLETE)
    code, waits = _supervise(tmp_path, segments)
    assert code == 0
    assert segments.folders == ["e1-4", "e1-4-resume-1"]
    assert waits == [60.0]
    assert "status=none stop=none retryable=true" in _lines(tmp_path)[0]


@pytest.mark.parametrize("code", [0, 1, 2])
def test_outcome_reads_a_log_with_no_end_line_as_retryable_only_after_a_signal(tmp_path, code):
    log = tmp_path / "calls.jsonl"
    with CallLog(log, SETTINGS, frame="uci"):
        pass
    log.write_text(log.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    assert outcome(log, code) == Outcome("none", None, retryable=False, rate_limited=False)
    assert outcome(log, -9) == Outcome("none", None, retryable=True, rate_limited=False)


def test_supervise_does_not_resume_a_crash_with_no_end_line(tmp_path):
    segments = Segments(CRASHED)
    assert _supervise(tmp_path, segments) == (1, [])
    assert len(segments.commands) == 1
    assert "code=1 status=none stop=none retryable=false" in _lines(tmp_path)[0]
    assert _lines(tmp_path)[0].endswith(" reason=crash")


@pytest.mark.parametrize(
    ("end", "reason"),
    [
        ({**INTERRUPTED, "retryable": True}, "operator"),
        ({**COMPLETE, "retryable": True}, "complete"),
        ({**API, "retryable": "true"}, "unresumable"),
        ({**API, "retryable": 1}, "unresumable"),
    ],
    ids=["interrupted", "complete", "string", "number"],
)
def test_only_a_failed_end_line_whose_retryable_is_true_is_resumed(tmp_path, end, reason):
    segments = Segments(end)
    _, waits = _supervise(tmp_path, segments)
    assert (waits, len(segments.commands)) == ([], 1)
    assert _lines(tmp_path)[0].endswith(f" retryable=false rate_limited=false reason={reason}")
    assert not (tmp_path / "e1-4-resume-1").exists()


@pytest.mark.parametrize("end", [PROJECTION, CEILING], ids=["projection", "ceiling"])
@pytest.mark.parametrize("marked", [False, True], ids=["as-written", "marked-retryable"])
def test_supervise_does_not_resume_a_projection_or_ceiling_stop(tmp_path, end, marked):
    segments = Segments({**end, "retryable": marked})
    code, waits = _supervise(tmp_path, segments)
    assert (code, waits, len(segments.commands)) == (2, [], 1)
    assert _lines(tmp_path)[0].endswith("retryable=false rate_limited=false reason=stop")
    assert not (tmp_path / "e1-4-resume-1").exists()


@pytest.mark.parametrize(
    ("end", "code", "status", "reason"),
    [
        (DETERMINISTIC, 2, "failed", "unresumable"),
        (INTERRUPTED, 130, "interrupted", "operator"),
        (ABSENT, 2, "absent", "unresumable"),
    ],
    ids=["deterministic", "interrupted", "no-log"],
)
def test_supervise_does_not_resume_a_deterministic_failure(tmp_path, end, code, status, reason):
    segments = Segments(end)
    assert _supervise(tmp_path, segments) == (code, [])
    assert len(segments.commands) == 1
    assert f"status={status} " in _lines(tmp_path)[0]
    assert _lines(tmp_path)[0].endswith(f" reason={reason}")
    assert _record(tmp_path)[-1] == (
        f"supervise done segments=1 last=e1-4 outcome={reason} exit={code}"
    )


def test_supervise_stops_after_retries_exhausted(tmp_path):
    segments = Segments(IDLE, API, KILLED)
    code, waits = _supervise(tmp_path, segments, retries=2)
    assert code == 128 + 9
    assert segments.folders == ["e1-4", "e1-4-resume-1", "e1-4-resume-2"]
    assert len(waits) == 2
    assert _lines(tmp_path)[-1].endswith("retryable=true rate_limited=false reason=exhausted")
    assert _record(tmp_path)[-1] == (
        "supervise done segments=3 last=e1-4-resume-2 outcome=exhausted exit=137"
    )


def test_no_retries_runs_one_segment(tmp_path):
    segments = Segments(IDLE)
    assert _supervise(tmp_path, segments, retries=0) == (2, [])
    assert len(segments.commands) == 1


def test_supervise_backs_off_between_segments(tmp_path):
    segments = Segments(*[IDLE] * 7, COMPLETE)
    _, waits = _supervise(tmp_path, segments, retries=7)
    assert waits == [60.0, 120.0, 240.0, 480.0, 900.0, 900.0, 900.0]
    assert [backoff(k) for k in (1, 4, 5)] == [60.0, 480.0, 900.0]


def test_a_rehearsal_is_never_resumed(tmp_path):
    segments = Segments(IDLE)
    assert _supervise(tmp_path, segments, rehearse=True) == (2, [])
    (command,) = segments.commands
    assert command[-1] == "--rehearse"
    assert segments.folders == [REHEARSAL]


def test_a_run_id_with_no_resume_folder_name_is_not_resumed(tmp_path):
    segments = Segments(IDLE)
    assert _supervise(tmp_path, segments, run_id="e1-4-resume") == (2, [])
    assert _lines(tmp_path, "e1-4-resume")[0].endswith(" reason=name")


@pytest.mark.parametrize(
    ("power", "taken", "reason"),
    [(True, None, "battery power"), (False, "calls.jsonl", "already holds calls.jsonl")],
    ids=["battery", "taken"],
)
def test_a_resume_launch_refuses_stops_the_run_with_two(tmp_path, power, taken, reason):
    if taken is not None:
        (tmp_path / "e1-4-resume-1").mkdir()
        (tmp_path / "e1-4-resume-1" / taken).write_text("x", encoding="utf-8")
    segments = Segments(IDLE)
    code, waits = _supervise(tmp_path, segments, power=power)
    assert (code, waits, len(segments.commands)) == (2, [60.0], 1)
    *_, refused, done = _record(tmp_path)
    assert refused.startswith("supervise resume=e1-4-resume-1 refused=")
    assert reason in refused
    assert done == "supervise done segments=1 last=e1-4 outcome=refused exit=2"
    assert "next=" not in "".join(_record(tmp_path))


def test_a_resume_whose_stopped_log_cannot_be_resumed_is_refused_before_its_folder(tmp_path):
    segments = Segments(IDLE, settings=dataclasses.replace(SETTINGS, guidance=Level.CELL))
    code, waits = _supervise(tmp_path, segments)
    assert (code, waits, len(segments.commands)) == (2, [60.0], 1)
    assert not (tmp_path / "e1-4-resume-1").exists()
    *_, refused, done = _record(tmp_path)
    assert refused.startswith("supervise resume=e1-4-resume-1 refused=")
    assert "was made with settings" in refused
    assert done == "supervise done segments=1 last=e1-4 outcome=refused exit=2"


def test_outcome_reads_an_unreadable_log_as_final_and_says_why(tmp_path, caplog):
    log = tmp_path / "calls.jsonl"
    log.write_text("not a log\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        found = outcome(log, -9)
    assert found == Outcome("unreadable", None, retryable=False, rate_limited=False)
    assert (
        f"supervise log={log} unreadable error=ReplayError: {log} is not a schema 2 call log"
    ) in caplog.messages


@pytest.mark.parametrize("end", [PROJECTION, CEILING], ids=["projection", "ceiling"])
def test_a_spend_stop_names_its_spend_projection_and_the_resume_under_a_raised_ceiling(
    tmp_path, end
):
    segments = Segments({**end, "usd": 3.0, "holdouts": 2})
    code, _ = _supervise(tmp_path, segments, holdouts=10)
    assert code == 2
    *_, line, warning, done = _record(tmp_path)
    assert line.endswith("reason=stop")
    assert warning == (
        f"supervise stop={end['stop']} usd=3.0000 holdouts=2 projected_usd=15.0000 "
        f"resume=launch <fresh-run-id> e1 --resume {tmp_path / 'e1-4' / 'calls.jsonl'} "
        f"--runs-dir {tmp_path} --ceiling <USD above projected_usd>"
    )
    assert done == "supervise done segments=1 last=e1-4 outcome=stop exit=2"


def test_a_spend_stops_resume_hint_carries_the_runs_flags(tmp_path):
    data = tmp_path / "data"
    _supervise(tmp_path, Segments(CEILING), in_flight=4, data_dir=data)
    warning = _record(tmp_path)[-2]
    assert warning.endswith(
        f"--resume {tmp_path / 'e1-4' / 'calls.jsonl'} --runs-dir {tmp_path} --data-dir {data} "
        "--in-flight 4 --ceiling <USD above projected_usd>"
    )


def test_a_spend_stops_resume_hint_carries_parallel_attempts_when_given(tmp_path):
    _supervise(tmp_path, Segments(CEILING), in_flight=4, parallel_attempts=3)
    warning = _record(tmp_path)[-2]
    assert warning.endswith(
        f"--runs-dir {tmp_path} --in-flight 4 --parallel-attempts 3 "
        "--ceiling <USD above projected_usd>"
    )


def test_a_spend_stops_resume_hint_parses_as_launch_under_a_root_with_a_space(tmp_path):
    root = tmp_path / "my runs"
    data = tmp_path / "my data"
    _supervise(root, Segments(CEILING), in_flight=4, data_dir=data)
    warning = _record(root)[-2]
    hint = warning.split(" resume=", 1)[1]
    assert hint.endswith(CEILING_PLACEHOLDER)
    command = hint.removesuffix(CEILING_PLACEHOLDER).removeprefix("launch <fresh-run-id> ")
    found = parser(None).parse_args(["launch", "e1-5", *shlex.split(command)])
    assert found.run == "e1"
    assert found.resume == root / "e1-4" / "calls.jsonl"
    assert found.runs_dir == root.resolve()
    assert found.data_dir == data
    assert found.in_flight == 4


def test_supervise_resolves_its_runs_root_and_refuses_an_empty_one():
    found = parser(None).parse_args(["supervise", "e1-4", "e1", "--runs-dir", "runs"])
    assert found.runs_dir == Path("runs").resolve()
    with pytest.raises(SystemExit):
        parser(None).parse_args(["supervise", "e1-4", "e1", "--runs-dir", ""])


def test_a_spend_stop_with_no_holdouts_recorded_projects_none(tmp_path):
    segments = Segments(CEILING)
    _supervise(tmp_path, segments, holdouts=10)
    warning = _record(tmp_path)[-2]
    assert warning.startswith("supervise stop=ceiling usd=0.0000 holdouts=none projected_usd=none ")


def test_a_raised_ceiling_goes_to_the_first_segment_alone(tmp_path):
    stopped = tmp_path / "e1-3" / "calls.jsonl"
    stopped.parent.mkdir()
    stopped.write_text("x\n", encoding="utf-8")
    segments = Segments(IDLE, COMPLETE)
    waits: list[float] = []
    context = Context(power=lambda: False, segment=segments, sleep=waits.append)
    (tmp_path / "e1-4").mkdir()
    argv = ["supervise", "e1-4", "e1", "--runs-dir", str(tmp_path), "--resume", str(stopped)]
    assert main([*argv, "--ceiling", "40.5"], context=context) == 0
    first, second = segments.commands
    assert (_arg(first, "--resume"), _arg(first, "--ceiling")) == (str(stopped), "40.5")
    assert _arg(second, "--resume") == str(tmp_path / "e1-4" / "calls.jsonl")
    assert _arg(second, "--ceiling") is None


def test_run_segment_runs_the_command_to_its_exit_with_its_output_appended(tmp_path):
    out, err = tmp_path / "out", tmp_path / "err"
    out.write_text("kept\n", encoding="utf-8")
    code = (
        "import os, sys; print(os.getpid(), os.getpgid(0) == os.getpid()); "
        "print('e', file=sys.stderr); sys.exit(3)"
    )
    pids: list[int] = []
    assert run_segment([sys.executable, "-c", code], out, err, pids.append) == 3
    assert out.read_text(encoding="utf-8") == f"kept\n{pids[0]} True\n"
    assert err.read_text(encoding="utf-8") == "e\n"


def test_the_command_supervises_with_the_contexts_runner_and_sleep(tmp_path):
    segments = Segments(IDLE, COMPLETE)
    waits: list[float] = []
    context = Context(power=lambda: False, runs_dir=tmp_path, segment=segments, sleep=waits.append)
    (tmp_path / "e1-4").mkdir()
    argv = ["supervise", "e1-4", "e1", "--runs-dir", str(tmp_path), "--in-flight", "4"]
    assert main(argv, context=context, out=io.StringIO()) == 0
    assert segments.folders == ["e1-4", "e1-4-resume-1"]
    assert segments.in_flight == ["4", "4"]
    assert waits == [60.0]


def test_the_command_forwards_the_data_root_the_stopped_log_and_the_rehearsal(tmp_path):
    data, stopped = tmp_path / "data", tmp_path / "e1-3" / "calls.jsonl"
    stopped.parent.mkdir()
    stopped.write_text("x\n", encoding="utf-8")
    segments = Segments(COMPLETE, COMPLETE)
    context = Context(power=lambda: False, segment=segments, sleep=_no_backoff)
    root = ["--runs-dir", str(tmp_path), "--data-dir", str(data)]
    (tmp_path / "e1-4" / REHEARSAL).mkdir(parents=True)
    assert main(["supervise", "e1-4", "e1", *root, "--resume", str(stopped)], context=context) == 0
    assert main(["supervise", "e1-4", "e1", *root, "--rehearse"], context=context) == 0
    resumed, rehearsed = segments.commands
    assert _arg(resumed, "--resume") == str(stopped)
    assert _arg(resumed, "--data-dir") == str(data)
    assert "--rehearse" not in resumed
    assert _arg(rehearsed, "--data-dir") == str(data)
    assert _arg(rehearsed, "--resume") is None
    assert rehearsed[-1] == "--rehearse"
    assert _arg(rehearsed, "--log") == str(tmp_path / "e1-4" / REHEARSAL / "calls.jsonl")


@pytest.mark.parametrize("rehearse", [False, True])
def test_the_score_command_writes_its_log_and_candidates_into_the_folder(tmp_path, rehearse):
    folder = tmp_path / "e1-4" / REHEARSAL if rehearse else tmp_path / "e1-4"
    command = score_command("e1", folder, rehearse=rehearse)
    assert command == (
        sys.executable,
        "-m",
        "bko.evaluate",
        "score",
        "e1",
        "--log",
        str(folder / "calls.jsonl"),
        "--candidates",
        str(folder / "holdout-candidates.jsonl"),
        "--fills",
        str(folder / "fills.jsonl"),
        *(["--rehearse"] if rehearse else []),
    )


def test_a_resumed_log_holds_every_call(tmp_path):
    """Assumption 4: a resume's own call log holds every call, its replayed ones included, so the
    last segment's log replays the whole run."""
    stopped = tmp_path / "stopped.jsonl"
    with CallLog(stopped, SETTINGS, frame="uci") as log:
        for _ in range(2):
            ask(
                GUIDANCE,
                2,
                send=ScriptedSend(reply([young(1), young(1)])),
                log=log,
                frame=UCI_FRAME,
            )
    resume = Resume(stopped, ScriptedSend(reply([young(1), young(1)])))
    resumed = tmp_path / "resumed.jsonl"

    def send(call: Call) -> Reply:
        answer = resume(call)
        assert isinstance(answer, Reply)
        return answer

    with CallLog(resumed, SETTINGS, answered=resume.answered, frame="uci") as log:
        for _ in range(3):
            ask(GUIDANCE, 2, send=send, log=log, frame=UCI_FRAME)
    lines = [json.loads(line) for line in resumed.read_text(encoding="utf-8").splitlines()]
    assert [line["call"] for line in lines if line["kind"] == "request"] == [1, 2, 3]
    assert [line["call"] for line in lines if line["kind"] == "reply"] == [1, 2, 3]
    assert lines[0]["resume"]["calls"] == 2


def test_a_signal_killed_last_segment_exits_128_plus_its_signal(tmp_path):
    assert _supervise(tmp_path, Segments(KILLED), retries=0) == (128 + 9, [])


def test_the_supervisor_and_each_child_record_their_pids(tmp_path):
    _supervise(tmp_path, Segments(IDLE, COMPLETE))
    lines = _record(tmp_path)
    assert lines[0] == f"supervise pid={os.getpid()}"
    assert lines[1] == f"supervise segment=0 child_pid={os.getpid()}"
    assert f"supervise segment=1 child_pid={os.getpid()}" in lines


@pytest.mark.parametrize("by", ["SIGTERM", "SIGINT", "SIGHUP", "STOP"])
def test_a_stop_during_backoff_claims_no_folder(tmp_path, by):
    segments = Segments(IDLE, COMPLETE)
    waits: list[float] = []

    def stopped(seconds: float) -> None:
        waits.append(seconds)
        if by == "STOP":
            (tmp_path / "e1-4" / "STOP").touch()
        else:
            os.kill(os.getpid(), getattr(signal, by))

    (tmp_path / "e1-4").mkdir()
    before = signal.getsignal(signal.SIGTERM)
    code = supervise(
        "e1-4",
        "e1",
        root=tmp_path,
        retries=5,
        segment=segments,
        sleep=stopped,
        power=lambda: False,
        platform="linux",
        settings=SETTINGS,
    )
    assert (code, waits, len(segments.commands)) == (2, [60.0], 1)
    assert not (tmp_path / "e1-4-resume-1").exists()
    assert _record(tmp_path)[-2:] == [
        f"supervise stop=operator by={by}",
        "supervise done segments=1 last=e1-4 outcome=operator exit=2",
    ]
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_stop_file_keeps_a_killed_segment_from_resuming(tmp_path):
    (tmp_path / "e1-4").mkdir()
    (tmp_path / "e1-4" / "STOP").touch()
    segments = Segments(KILLED)
    code = supervise(
        "e1-4",
        "e1",
        root=tmp_path,
        retries=5,
        segment=segments,
        sleep=_no_backoff,
        power=lambda: False,
        platform="linux",
        settings=SETTINGS,
    )
    assert (code, len(segments.commands)) == (128 + 9, 1)
    assert _record(tmp_path)[-3:] == [
        "supervise stop=operator by=STOP",
        (
            f"supervise segment=0 folder={tmp_path / 'e1-4'} code=-9 status=none stop=none "
            "retryable=true rate_limited=false reason=operator"
        ),
        "supervise done segments=1 last=e1-4 outcome=operator exit=137",
    ]


SLOW_CHILD: Final = """
import sys, time
from pathlib import Path
from bko.generate.log import CallLog
from bko.generate.messages import SETTINGS
log = Path(sys.argv[1])
with CallLog(log, SETTINGS, frame="uci"):
    try:
        (log.parent / "ready").touch()
        time.sleep(60)
    except KeyboardInterrupt:
        time.sleep(0.5)
        raise
"""
"""A stand-in for `score`: on `SIGINT` it waits longer than `subprocess.run`'s 0.25 s kill grace
before its call log writes the `interrupted` end line, and a second `SIGINT` would cut that off."""

SUPERVISOR: Final = """
import sys
from pathlib import Path
from bko.evaluate.supervise import run_segment, supervise
from bko.generate.messages import SETTINGS
root, child = Path(sys.argv[1]), sys.argv[2]
def slow(command, out, err, started):
    log = command[command.index("--log") + 1]
    return run_segment([sys.executable, "-c", child, log], out, err, started)
code = supervise(
    "e1-4",
    "e1",
    root=root,
    retries=5,
    segment=slow,
    power=lambda: False,
    platform="linux",
    settings=SETTINGS,
)
sys.exit(code)
"""
"""The supervisor in its own process, its segment `SLOW_CHILD` rather than a paid `score`."""


def _appears(path: Path, *, timeout: float = 30.0) -> bool:
    """Whether `path` exists within `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("how", ["group-sigint", "sigterm"])
def test_an_operator_signal_stops_the_run_at_the_childs_interrupted_end_line(tmp_path, how):
    folder = tmp_path / "e1-4"
    folder.mkdir()
    with (tmp_path / "out").open("wb") as out, (tmp_path / "err").open("wb") as err:
        process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", SUPERVISOR, str(tmp_path), SLOW_CHILD],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
    try:
        assert _appears(folder / "ready"), (tmp_path / "err").read_text(encoding="utf-8")
        if how == "group-sigint":
            os.killpg(process.pid, signal.SIGINT)
        else:
            os.kill(process.pid, signal.SIGTERM)
        code = process.wait(timeout=30)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    assert code == 128 + signal.SIGINT, (tmp_path / "err").read_text(encoding="utf-8")
    end = json.loads((folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (end["kind"], end["status"]) == ("end", "interrupted")
    assert not (tmp_path / "e1-4-resume-1").exists()
    by = "SIGINT" if how == "group-sigint" else "SIGTERM"
    assert _record(tmp_path)[-3:] == [
        f"supervise stop=operator by={by}",
        (
            f"supervise segment=0 folder={folder} code=-2 status=interrupted stop=none "
            "retryable=false rate_limited=false reason=operator"
        ),
        "supervise done segments=1 last=e1-4 outcome=operator exit=130",
    ]


def test_a_resume_that_cannot_start_releases_its_folder_and_exits_two(tmp_path):
    scripted = Segments(IDLE)

    def missing(
        command: Sequence[str], out: Path, err: Path, started: Callable[[int], None]
    ) -> int:
        if not scripted._ends:
            raise FileNotFoundError(2, "No such file or directory", command[0])
        return scripted(command, out, err, started)

    (tmp_path / "e1-4").mkdir()
    code = supervise(
        "e1-4",
        "e1",
        root=tmp_path,
        retries=5,
        segment=missing,
        sleep=lambda seconds: None,
        power=lambda: False,
        platform="darwin",
        now=lambda: NOW,
        settings=SETTINGS,
    )
    assert code == 2
    assert sorted(path.name for path in (tmp_path / "e1-4-resume-1").iterdir()) == ["launch.log"]
    assert _record(tmp_path)[-2:] == [
        ("supervise error=FileNotFoundError: [Errno 2] No such file or directory: 'caffeinate'"),
        "supervise done segments=2 last=e1-4-resume-1 outcome=error exit=2",
    ]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["supervise", "e1-4", "e1"], "launch.log"),
        (["supervise", "e1-4", "e9"], "no run named 'e9'"),
    ],
    ids=["no-folder", "unknown-run"],
)
def test_the_command_maps_a_supervisor_that_cannot_run_to_two(tmp_path, caplog, argv, message):
    context = Context(power=lambda: False, segment=Segments(), sleep=_no_backoff)
    with caplog.at_level(logging.ERROR):
        code = main([*argv, "--runs-dir", str(tmp_path)], context=context, out=io.StringIO())
    assert code == 2
    assert message in caplog.text


def test_the_command_forwards_parallel_attempts_to_every_segment_when_given(tmp_path):
    segments, unset = Segments(IDLE, COMPLETE), Segments(COMPLETE)
    for given, run_id, flags in (
        (segments, "e1-4", ["--parallel-attempts", "4"]),
        (unset, "e1-5", []),
    ):
        context = Context(
            power=lambda: False, runs_dir=tmp_path, segment=given, sleep=lambda _: None
        )
        (tmp_path / run_id).mkdir()
        argv = ["supervise", run_id, "e1", "--runs-dir", str(tmp_path), *flags]
        assert main(argv, context=context, out=io.StringIO()) == 0
    assert [_arg(command, "--parallel-attempts") for command in segments.commands] == ["4", "4"]
    assert all("--parallel-attempts" not in command for command in unset.commands)
