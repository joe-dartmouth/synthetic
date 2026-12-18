"""`python -m bko.evaluate launch`: start a paid `score` run detached, awake and on mains power.

ADR `research/e1-evaluation-protocol` records the run's spend rules and `docs/DEVELOPMENT.md`
(Evaluation) the protocol this command carries out. A paid run lost to a laptop sleeping on battery
with a call in flight is what the checks here prevent: the command refuses to start when the machine
reports battery power, starts `supervise` (`bko.evaluate.supervise`), which runs `score` and
resumes its API-caused stops, in its own session with `caffeinate` holding the machine awake
(macOS; elsewhere it records that nothing holds it awake), sends its stdout and stderr to the run
folder's `scores.csv` and `scores.log`, with the call log, the candidates file and the fills file
beside them, and the fits file for a run with a comparator arm outside the lock, records what it
checked and ran in `launch.log`, and prints the command that watches the folder.
A rehearsal (`score --rehearse`, `bko.evaluate.rehearse`) launches the same way into the
`rehearsal` folder inside the run's folder, which leaves the run's own folder free for the run.
It creates the two output files exclusively before it starts the process, so two launches into one
folder cannot both start, and removes them if the process cannot start or `launch.log` cannot be
written, so a failed launch leaves the folder free. A failed claim writes nothing. A process that
cannot start leaves an `error=<type>: <message>` line in `launch.log`, which is appended to, so the
line survives a retry; a started process whose `pid=` line cannot be written is still reported
started, with a WARNING. A dry run writes `launch.log` and starts nothing. A resume
(`score --resume`) launches into a new folder with the same checks, and refuses a stopped log
inside that folder or one a later segment already resumed (`superseded`); a ceiling or projection
stop's raised ceiling is forwarded as `--ceiling` and recorded in `launch.log`. A run id whose
first supervised resume folder, `<run_id>-resume-1`, is not a `RUN_ID` is refused unless no resume
is asked (`--retries 0`). The data root, the runs root and the stopped log are forwarded as
absolute paths. `check_folder`, `claim`, `release`, `append`, `awake` and
`score_command` are the checks, claim, keep-awake and command a supervisor's resume reuses.
"""

from __future__ import annotations

import logging
import shlex
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from bko.baselines.bench import is_bench_arm
from bko.datasets.run_folders import RUN_ID
from bko.evaluate.errors import EvaluationError
from bko.evaluate.named_runs import RUNS
from bko.evaluate.resumes import raised_line, superseded
from bko.generate.resume_guard import Raised


logger = logging.getLogger(__name__)

TAKEN: Final = (
    "calls.jsonl",
    "scores.csv",
    "scores.log",
    "holdout-candidates.jsonl",
    "fills.jsonl",
    "fits.jsonl",
)
"""The roles a run of record writes; a folder that holds any of them holds a run."""

REHEARSAL: Final = "rehearsal"
"""The folder inside a run's folder its rehearsal writes, so it never takes the run's own roles."""

AWAKE: Final = ("caffeinate", "-i", "-s")
"""The prefix that holds a macOS machine awake while the command after it runs."""

RETRIES: Final = 5
"""The resumes a launched run's supervisor makes at most unless told otherwise."""

MAX_RETRIES: Final = 20
"""The most resumes `--retries` accepts: each resume can repay its stopped calls."""

BATTERY: Final = "'Battery Power'"
"""What `pmset -g batt` prints between quotes when the machine runs on its battery."""

type Power = Callable[[], bool | None]
"""Whether the machine runs on battery: True, False, or None when it cannot be checked."""

type Spawn = Callable[[Sequence[str], Path, Path], int]
"""Start a command detached with its stdout and stderr in two files, and return its process id."""


def on_battery() -> bool | None:
    """Whether the machine reports battery power: `pmset -g batt` on macOS, None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            ["/usr/bin/pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("pmset unreadable error=%s", type(exc).__name__)
        return None
    if result.returncode != 0:
        logger.warning("pmset unreadable returncode=%d", result.returncode)
        return None
    return BATTERY in result.stdout


def awake(platform: str) -> tuple[str, ...]:
    """The prefix that holds the machine awake while a command runs: `AWAKE` on macOS, else none."""
    return AWAKE if platform == "darwin" else ()


def utc_now() -> datetime:
    """The current time in UTC, the launch log's default clock."""
    return datetime.now(UTC)


def spawn(command: Sequence[str], out: Path, err: Path) -> int:
    """Start `command` in its own session with stdin closed and stdout and stderr in files."""
    with out.open("ab") as stdout, err.open("ab") as stderr:
        process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    return process.pid


@dataclass(frozen=True, slots=True)
class Launch:
    """What `launch` did.

    Attributes:
        folder: The run folder.
        command: The command it started, or would start in a dry run.
        watch: The command that watches the folder.
        started: Whether the process started.
        pid: Its process id, or None in a dry run.
    """

    folder: Path
    command: tuple[str, ...]
    watch: str
    started: bool
    pid: int | None


def launch(  # ruff: ignore[too-many-arguments]
    run_id: str,
    run: str,
    *,
    root: Path,
    data_dir: Path | None = None,
    dry_run: bool = False,
    rehearse: bool = False,
    resume: Path | None = None,
    raised: Raised | None = None,
    in_flight: int | None = None,
    parallel_attempts: int | None = None,
    retries: int = RETRIES,
    power: Power = on_battery,
    start: Spawn = spawn,
    platform: str = sys.platform,
    now: Callable[[], datetime] = utc_now,
) -> Launch:
    """Start `supervise` for the named `run` into `root/<run_id>`, or only write the folder's roles.

    The supervisor runs `score` there and resumes its API-caused stops (`bko.evaluate.supervise`).

    Args:
        run_id: The run's id, such as `e1-4`.
        run: The named run `score` takes: its entry, `<entry>` or `<entry>-<word>`, is the run
            id's.
        root: The run folders' root.
        data_dir: The data root `score` reads, forwarded as an absolute path, or its default.
        dry_run: Write the folder's roles and the log, and start nothing.
        rehearse: Rehearse the run on canned replies, into `root/<run_id>/rehearsal`.
        resume: The call log of a stopped run to resume, or None for a new run.
        raised: The ceiling or projection stop `resume` ended on, with the ceiling raised for it
            (`resumable`), forwarded as `--ceiling`; None for any other.
        in_flight: The calls `score` keeps in flight, forwarded as `--in-flight`; None forwards
            nothing, so `score`'s default holds.
        parallel_attempts: A free arm's attempts `score` runs at once, forwarded as
            `--parallel-attempts`; None forwards nothing.
        retries: The resumes the supervisor makes at most, forwarded as `--retries`.
        power: Whether the machine runs on battery.
        start: Starts the command detached.
        platform: `sys.platform`; `caffeinate` holds the machine awake on `darwin` only.
        now: The clock the log's line reads.

    Raises:
        EvaluationError: If `run_id` is not a run id of record of `run`'s entry, or asks for
            resumes (`retries` above 0, no `rehearse`) while `<run_id>-resume-1` is not a
            `RUN_ID`, `rehearse` is given with `resume`, `resume` is not a file, lies inside the
            folder or is `superseded` under `root`, the machine
            reports battery power, or on macOS its power cannot be read, the folder already holds
            the call log, the scores, their log, the candidates file or the fills file, the
            output files cannot be claimed, or the process cannot start.
        OSError: If `launch.log`'s first lines cannot be written; the claimed files are removed
            first. A failure to write the `pid=` line after the process started is logged as a
            WARNING instead, and the launch is reported started.
    """
    folder = root / run_id / REHEARSAL if rehearse else root / run_id
    match = RUN_ID.fullmatch(run_id)
    resumes = retries > 0 and not rehearse and match is not None and match["entry"] is not None
    if resumes and RUN_ID.fullmatch(f"{run_id}-resume-1") is None:
        msg = (
            f"{run_id}-resume-1 is not a run id, so the supervisor could resume no stop of "
            f"{run_id!r}; launch under a fresh run id, such as the next free "
            f"{run_id.partition('-')[0]}-<n>, or pass --retries 0"
        )
        raise EvaluationError(msg)
    battery = check_folder(
        run_id, run, folder, rehearse=rehearse, resume=resume, power=power, platform=platform
    )
    if resume is not None:
        superseded(resume, root)
    held = awake(platform)
    command = (
        *held,
        sys.executable,
        "-m",
        "bko.evaluate",
        "supervise",
        run_id,
        run,
        "--retries",
        str(retries),
        "--runs-dir",
        str(root.absolute()),
        *(["--resume", str(resume.absolute())] if resume is not None else []),
        *(["--ceiling", repr(raised.ceiling)] if raised is not None else []),
        *(["--data-dir", str(data_dir.absolute())] if data_dir is not None else []),
        *(["--rehearse"] if rehearse else []),
        *(["--in-flight", str(in_flight)] if in_flight is not None else []),
        *(["--parallel-attempts", str(parallel_attempts)] if parallel_attempts is not None else []),
    )
    folder.mkdir(parents=True, exist_ok=True)
    out, err = folder / "scores.csv", folder / "scores.log"
    reading = "unchecked" if battery is None else "mains"
    lines = [
        (
            f"launched {now().strftime('%Y-%m-%dT%H:%M:%SZ')} run={run} dry_run={dry_run} "
            f"rehearse={str(rehearse).lower()} "
            f"resume={resume.absolute() if resume is not None else 'none'}"
        ),
        *([] if raised is None else [raised_line(raised)]),
        f"power={reading}",
        f"awake={'caffeinate' if held else 'none'}",
        f"command={shlex.join(command)}",
    ]
    claimed = () if dry_run else _claim(out, err)
    record = folder / "launch.log"
    try:
        append(record, lines)
    except BaseException:
        release(claimed)
        raise
    pid = None if dry_run else _start(start, command, claimed, record)
    try:
        append(record, [f"pid={pid}"])
    except OSError as exc:
        logger.warning("launch pid=%s unrecorded error=%s: %s", pid, type(exc).__name__, exc)
    watch = f"tail -f {shlex.quote(str(err))}"
    logger.info("launch folder=%s power=%s dry_run=%s pid=%s", folder, reading, dry_run, pid)
    return Launch(folder, command, watch, started=not dry_run, pid=pid)


def score_command(
    run: str,
    folder: Path,
    *,
    data_dir: Path | None = None,
    rehearse: bool = False,
    resume: Path | None = None,
    ceiling: float | None = None,
    in_flight: int | None = None,
    parallel_attempts: int | None = None,
) -> tuple[str, ...]:
    """The `score` command that runs `run` into `folder`, its paths absolute where given.

    A run with a comparator arm outside the lock (`bko.baselines.bench.BENCH`) also writes its
    fits file, `--fits`, which `score` requires of it and refuses of any other run.

    Args:
        run: The named run.
        folder: The folder its call log, candidates file and fills file go to.
        data_dir: The data root, or None for `score`'s default.
        rehearse: Rehearse the run on canned replies.
        resume: The call log of a stopped run to resume, or None.
        ceiling: The ceiling raised for that resume, forwarded as `--ceiling`, or None.
        in_flight: The calls in flight, or None for `score`'s default.
        parallel_attempts: A free arm's attempts run at once, or None for `score`'s default.

    Returns:
        The command, starting with the interpreter.
    """
    return (
        sys.executable,
        "-m",
        "bko.evaluate",
        "score",
        run,
        *(["--resume", str(resume.absolute())] if resume is not None else []),
        *(["--ceiling", repr(ceiling)] if ceiling is not None else []),
        "--log",
        str(folder / "calls.jsonl"),
        "--candidates",
        str(folder / "holdout-candidates.jsonl"),
        "--fills",
        str(folder / "fills.jsonl"),
        *(["--fits", str(folder / "fits.jsonl")] if _has_bench_arm(run) else []),
        *(["--data-dir", str(data_dir.absolute())] if data_dir is not None else []),
        *(["--rehearse"] if rehearse else []),
        *(["--in-flight", str(in_flight)] if in_flight is not None else []),
        *(["--parallel-attempts", str(parallel_attempts)] if parallel_attempts is not None else []),
    )


def _has_bench_arm(run: str) -> bool:
    """Whether the named run `run` has a comparator arm outside the lock; False for no such run."""
    named = RUNS.get(run)
    return named is not None and any(is_bench_arm(arm) for arm in named.experiment.arms)


def check_folder(
    run_id: str,
    run: str,
    folder: Path,
    *,
    rehearse: bool,
    resume: Path | None,
    power: Power,
    platform: str,
) -> bool | None:
    """Refuse the arguments, then the power, then a folder that already holds a run.

    Returns:
        The power reading: False on mains, None when it cannot be read off macOS.

    Raises:
        EvaluationError: As `launch`, for each check on its arguments, the power and the folder.
    """
    _refuse_arguments(run_id, run, folder, rehearse=rehearse, resume=resume)
    battery = _mains(power, platform)
    taken = [name for name in TAKEN if (folder / name).exists()]
    if taken:
        msg = f"{folder} already holds {', '.join(taken)}; a run of record gets a new folder"
        raise EvaluationError(msg)
    return battery


def claim(folder: Path) -> tuple[Path, Path]:
    """Make `folder` and claim its `scores.csv` and `scores.log` exclusively.

    Returns:
        The two files, for `release`.

    Raises:
        EvaluationError: As `_claim`.
    """
    folder.mkdir(parents=True, exist_ok=True)
    return _claim(folder / "scores.csv", folder / "scores.log")


def _refuse_arguments(
    run_id: str,
    run: str,
    folder: Path,
    *,
    rehearse: bool,
    resume: Path | None,
) -> None:
    """Refuse the arguments `launch` names before it reads the power or touches the folder.

    Raises:
        EvaluationError: As `launch`, for each check on its arguments.
    """
    match = RUN_ID.fullmatch(run_id)
    if match is None or match["entry"] is None:
        msg = f"{run_id!r} is not a run id of record, such as e1-4"
        raise EvaluationError(msg)
    if run.partition("-")[0] != match["entry"]:
        msg = f"{run_id!r} is not a run id of the run {run!r}, such as {run.partition('-')[0]}-4"
        raise EvaluationError(msg)
    if rehearse and resume is not None:
        msg = "a rehearsal answers every call with canned replies, so it resumes nothing"
        raise EvaluationError(msg)
    if resume is not None and not resume.is_file():
        msg = f"the resume source {resume} is not a file"
        raise EvaluationError(msg)
    if resume is not None and resume.resolve().is_relative_to(folder.resolve()):
        msg = f"the resume source {resume} lies inside {folder}, the folder the resume writes"
        raise EvaluationError(msg)


def _mains(power: Power, platform: str) -> bool | None:
    """The power reading, refused on battery and, on macOS, when it cannot be read.

    Raises:
        EvaluationError: As `launch`, for the power checks.
    """
    battery = power()
    if battery:
        msg = (
            "the machine reports battery power; a paid run lost to sleep is lost money, so plug in"
        )
        raise EvaluationError(msg)
    if battery is None and platform == "darwin":
        msg = "pmset could not report the machine's power, so mains power cannot be confirmed"
        raise EvaluationError(msg)
    return battery


def _start(start: Spawn, command: Sequence[str], claimed: Sequence[Path], record: Path) -> int:
    """Start `command` with its output in the claimed files; release them if it fails.

    A failure writes `error=<type>: <message>` to the launch log first, then removes the claimed
    files; a launch log that cannot take that line is logged as a WARNING.

    Raises:
        EvaluationError: If the process cannot start, an `OSError`; any other failure propagates.
    """
    out, err = claimed
    try:
        return start(command, out, err)
    except BaseException as exc:
        reason = " ".join(str(exc).split())
        try:
            append(record, [f"error={type(exc).__name__}: {reason}"])
        except OSError as unwritten:
            logger.warning(
                "launch error unrecorded error=%s: %s", type(unwritten).__name__, unwritten
            )
        release(claimed)
        if not isinstance(exc, OSError):
            raise
        msg = f"{command[0]} could not start: {exc}"
        raise EvaluationError(msg) from exc


def append(record: Path, lines: Sequence[str]) -> None:
    """Append `lines` to the launch log at `record`, so earlier launches' lines survive."""
    with record.open("a", encoding="utf-8") as appending:
        appending.write("".join(f"{line}\n" for line in lines))


def release(claimed: Sequence[Path]) -> None:
    """Remove the files a launch claimed, so the folder is free again."""
    for path in claimed:
        path.unlink(missing_ok=True)


def _claim(out: Path, err: Path) -> tuple[Path, Path]:
    """Create `out` and `err` exclusively, so one launch alone owns the folder.

    Returns:
        The two files, for `release`.

    Raises:
        EvaluationError: If another launch created either file first, or either cannot be
            created; any file made is removed first.
    """
    made: list[Path] = []
    try:
        for path in (out, err):
            path.open("x").close()
            made.append(path)
    except FileExistsError:
        release(made)
        msg = f"{out.parent} already holds a run's output; another launch started first"
        raise EvaluationError(msg) from None
    except OSError as exc:
        release(made)
        msg = f"{out.parent} could not claim a run's output: {exc}"
        raise EvaluationError(msg) from exc
    return out, err
