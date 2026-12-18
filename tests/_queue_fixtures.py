"""Fake jobs and runners for the queue's tests: real child processes that block on FIFOs.

A fake job is `JOB` run as `python -P -c JOB <op> <arg>...`, each op in order: `touch` writes a
file relative to its stage, `count` appends a line to an absolute file, `ready` creates one,
`wait` blocks opening a FIFO until a writer opens it (`release`), `probe` writes its working
directory, `sys.path` and environment, `start` and `end` append a timestamp, `exit` exits,
`ignore` ignores SIGTERM, `orphan` forks a child into the job's group that writes its pid beside
a FIFO and blocks on it, and `finally` runs the rest under `interrupted_by_termination` with a
`finally` that writes a file. No job sleeps. `RUNNER` runs `queue_runner.run` in its own process
over jobs from a JSON file, and `CLI` runs `python -m bko.evaluate queue run` over them, so a
test can signal or kill it; `reap` kills what a test's runners and jobs left at its teardown.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Final, Literal

from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_admission import Machine
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_state import State, alive, load


GUARD: Final = 60.0
"""The most seconds any wait in these tests takes before it fails."""

COMMIT: Final = ("c0ffee", "false")
"""The clean checkout every fake runner reads."""

REQUESTS: Final = (("fake", "f-1"),)
"""The requests every fake tag records."""

JOB: Final = """
import json, os, signal, sys, time
def act(ops):
    while ops:
        op, arg, ops = ops[0], ops[1], ops[2:]
        if op == "finally":
            from bko.evaluate.scoring import interrupted_by_termination
            with interrupted_by_termination():
                try:
                    act(ops)
                finally:
                    with open(arg, "w") as stream:
                        stream.write("finally\\n")
            return
        if op == "touch":
            with open(arg, "w") as stream:
                stream.write(arg + "\\n")
        elif op == "count":
            with open(arg, "a") as stream:
                stream.write("ran\\n")
        elif op == "ready":
            open(arg, "w").close()
        elif op == "wait":
            open(arg).close()
        elif op == "probe":
            names = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TMPDIR", "PYTHONPATH", "SECRET")
            env = {name: os.environ.get(name) for name in names}
            with open(arg, "w") as stream:
                json.dump({"cwd": os.getcwd(), "path": sys.path, "env": env}, stream)
        elif op in ("start", "end"):
            with open(arg, "a") as stream:
                stream.write(f"{op} {time.time_ns()}\\n")
        elif op == "exit":
            sys.exit(int(arg))
        elif op == "ignore":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        elif op == "orphan" and os.fork() == 0:
            with open(arg + ".pid", "w") as stream:
                stream.write(str(os.getpid()))
            open(arg).close()
            os._exit(0)
act(sys.argv[1:])
"""
"""The fake job."""

PROGRAM: Final = (sys.executable, "-P", "-c", JOB)
"""What every fake job's argument list follows."""

RUNNER: Final = """
import json, logging, sys
from contextlib import nullcontext
from pathlib import Path
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_admission import Machine
from bko.evaluate.queue_runner import run
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
config = json.loads(Path(sys.argv[1]).read_text())
tuples = ("argv", "outputs", "optional", "needs")
jobs = [
    Job(**{k: tuple(v) if k in tuples else v for k, v in job.items()})
    for job in config["jobs"]
]
machine = Machine(
    program=tuple(config["program"]),
    commit=lambda: tuple(config["commit"]),
    power=lambda: False,
    awake=lambda: nullcontext("none"),
    load=lambda: 0.0,
    grace=config["grace"],
)
code = run(
    config["tag"],
    [tuple(pair) for pair in config["requests"]],
    cpus=config["cpus"],
    gpus=config["gpus"],
    runs_dir=Path(config["runs"]),
    planner=lambda complete: jobs,
    machine=machine,
)
sys.exit(code)
"""
"""`queue_runner.run` in its own process, over the jobs of the JSON file its argument names."""

CLI: Final = """
import functools, json, sys
from contextlib import nullcontext
from pathlib import Path
from bko.evaluate import queue, queue_admission, queue_runner
from bko.evaluate.__main__ import configure_logging, main
from bko.evaluate.queue_jobs import Job
configure_logging()
config = json.loads(Path(sys.argv[1]).read_text())
tuples = ("argv", "outputs", "optional", "needs")
jobs = [
    Job(**{k: tuple(v) if k in tuples else v for k, v in job.items()})
    for job in config["jobs"]
]
queue.plan = lambda *_args, **_kwargs: jobs
queue_runner.Machine = functools.partial(
    queue_admission.Machine,
    program=tuple(config["program"]),
    commit=lambda: tuple(config["commit"]),
    power=lambda: False,
    awake=lambda: nullcontext("none"),
    load=lambda: 0.0,
    grace=config["grace"],
)
requests = ["=".join(pair) for pair in config["requests"]]
argv = ["queue", "run", config["tag"], *requests, "--runs-dir", config["runs"]]
argv += ["--cpus", str(config["cpus"]), "--gpus", str(config["gpus"])]
sys.exit(main(argv))
"""
"""`python -m bko.evaluate queue run` in its own process, its planner and machine faked."""

SPAWNED: list[subprocess.Popen[bytes]] = []
"""Every runner process a test started, which `reap` kills if it still runs."""


def job(
    name: str,
    folder: str,
    ops: Sequence[str] = (),
    *,
    outputs: Sequence[str] = (),
    optional: Sequence[str] = (),
    needs: Sequence[str] = (),
    commit: Literal["folder", "files"] = "folder",
    cpu: int = 1,
    gpu: int = 0,
) -> Job:
    """A fake job `<name>/score` writing `ops`' files, its log `<folder>/scores.log`."""
    return Job(
        id=name,
        stage="score",
        run=name.partition("/")[0],
        family="fake",
        folder=folder,
        argv=tuple(ops),
        stdout=f"{folder}/{name.replace('/', '-')}.out",
        stderr=f"{folder}/{name.replace('/', '-')}.log",
        outputs=tuple(outputs),
        optional=tuple(optional),
        commit=commit,
        needs=tuple(needs),
        cpu=cpu,
        gpu=gpu,
    )


def machine(**changes: object) -> Machine:
    """A machine of fake jobs, a clean checkout, mains power, no hold awake and no load."""
    base = Machine(
        program=PROGRAM,
        commit=lambda: COMMIT,
        power=lambda: False,
        awake=lambda: nullcontext("none"),
        load=lambda: 0.0,
    )
    return replace(base, **changes)


def bounded[T](call: Callable[[], T]) -> T:
    """`call()` on a thread, failing the test if it runs past `GUARD` seconds."""
    result: list[T] = []
    errors: list[BaseException] = []

    def body() -> None:
        try:
            result.append(call())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(GUARD)
    assert not thread.is_alive(), f"the call ran past {GUARD} s"
    if errors:
        raise errors[0]
    return result[0]


class Started:
    """`call()` on a daemon thread, whose result or exception `result` returns or raises."""

    def __init__(self, call: Callable[[], int]) -> None:
        """Start `call` on its thread."""
        self._result: list[int] = []
        self._errors: list[BaseException] = []

        def body() -> None:
            try:
                self._result.append(call())
            except BaseException as exc:
                self._errors.append(exc)

        self._thread = threading.Thread(target=body, daemon=True)
        self._thread.start()

    def result(self) -> int:
        """The call's result within `GUARD` seconds, or its exception raised here."""
        self._thread.join(GUARD)
        assert not self._thread.is_alive(), f"the call ran past {GUARD} s"
        if self._errors:
            raise self._errors[0]
        return self._result[0]


def until(check: Callable[[], bool], what: str) -> None:
    """Wait for `check()` within `GUARD` seconds, failing with `what` otherwise."""
    deadline = time.monotonic() + GUARD
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def fifo(path: Path) -> Path:
    """Make a FIFO at `path`, which a `wait` op blocks on until `release`."""
    os.mkfifo(path)
    return path


def release(path: Path) -> threading.Thread:
    """Open the FIFO `path` for writing on a daemon thread, unblocking one `wait` on it."""

    def body() -> None:
        with path.open("w", encoding="utf-8"):
            pass

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread


def state(runs: Path, tag: str = "t") -> State:
    """The tag's state, which must exist."""
    found = load(runs / "queue" / tag)
    assert found is not None
    return found


def job_state(runs: Path, name: str, tag: str = "t") -> str | None:
    """`name`'s recorded state, or None before the tag's state exists."""
    found = load(runs / "queue" / tag)
    return None if found is None else found.jobs[name].state


def running_pid(runs: Path, name: str, tag: str = "t") -> int:
    """`name`'s pid once the tag records it running with one, within `GUARD` seconds."""

    def recorded() -> int | None:
        found = load(runs / "queue" / tag)
        if found is None or found.jobs[name].state != "running":
            return None
        return found.jobs[name].pid

    until(lambda: recorded() is not None, f"{name} to be recorded running")
    pid = recorded()
    assert pid is not None
    return pid


def runner_process(
    tmp_path: Path,
    jobs: Sequence[Job],
    *,
    cpus: int = 4,
    gpus: int = 0,
    grace: float = 30,
    cli: bool = False,
) -> subprocess.Popen[bytes]:
    """Start `RUNNER`, or `CLI`, over `jobs` under `tmp_path / "runs"`, tag `t`.

    Its stderr goes to `runner.log`.
    """
    config = {
        "tag": "t",
        "requests": [list(pair) for pair in REQUESTS],
        "cpus": cpus,
        "gpus": gpus,
        "runs": str(tmp_path / "runs"),
        "program": list(PROGRAM),
        "commit": list(COMMIT),
        "grace": grace,
        "jobs": [asdict(item) for item in jobs],
    }
    path = tmp_path / "runner.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with (tmp_path / "runner.log").open("wb") as err:
        process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-P", "-c", CLI if cli else RUNNER, str(path)],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err,
            start_new_session=True,
        )
    SPAWNED.append(process)
    return process


def reap(tmp_path: Path) -> None:
    """Kill each runner a test started that still runs, and each live job its tags record running.

    A job counts as live when its recorded start time still matches (`queue_state.alive`), so no
    reused pid is killed.
    """
    while SPAWNED:
        process = SPAWNED.pop()
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(GUARD)
    queues = tmp_path / "runs" / "queue"
    for directory in sorted(queues.iterdir()) if queues.is_dir() else []:
        try:
            found = load(directory)
        except EvaluationError:
            continue
        for record in [] if found is None else found.jobs.values():
            if record.state == "running" and record.pid is not None and alive(record):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(record.pid, signal.SIGKILL)


def gone(pid: int) -> bool:
    """Whether no process `pid` exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False
