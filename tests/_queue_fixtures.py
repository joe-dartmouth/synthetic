"""Fake jobs and runners for the queue's tests: real child processes that block on FIFOs.

A fake job is `JOB` run as `python -P -c JOB <op> <arg>...`, each op in order: `touch` writes a
file relative to its stage, `count` appends a line to an absolute file, `ready` creates one,
`wait` blocks opening a FIFO until a writer opens it (`release`), `probe` writes its working
directory, `sys.path` and environment, `start` and `end` append a timestamp, `exit` exits, and
`finally` runs the rest under `interrupted_by_termination` with a `finally` that writes a file.
No job sleeps. `RUNNER` runs `queue_runner.run` in its own process over jobs from a JSON file, so
a test can kill it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Final, Literal

from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import Machine
from bko.evaluate.queue_state import State, load


GUARD: Final = 60.0
"""The most seconds any wait in these tests takes before it fails."""

COMMIT: Final = ("c0ffee", "false")
"""The clean checkout every fake runner reads."""

REQUESTS: Final = (("fake", "f-1"),)
"""The requests every fake tag records."""

JOB: Final = """
import json, os, sys, time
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
            names = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TMPDIR", "SECRET")
            env = {name: os.environ.get(name) for name in names}
            with open(arg, "w") as stream:
                json.dump({"cwd": os.getcwd(), "path": sys.path, "env": env}, stream)
        elif op in ("start", "end"):
            with open(arg, "a") as stream:
                stream.write(f"{op} {time.time_ns()}\\n")
        elif op == "exit":
            sys.exit(int(arg))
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
from bko.evaluate.queue_runner import Machine, run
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


def started(call: Callable[[], int]) -> tuple[threading.Thread, list[int]]:
    """`call()` on a daemon thread; the list receives its result."""
    result: list[int] = []
    thread = threading.Thread(target=lambda: result.append(call()), daemon=True)
    thread.start()
    return thread, result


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


def runner_process(
    tmp_path: Path, jobs: Sequence[Job], *, cpus: int = 4, gpus: int = 0, grace: float = 30
) -> subprocess.Popen[bytes]:
    """Start `RUNNER` over `jobs` under `tmp_path / "runs"`, tag `t`; stderr to `runner.log`."""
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
        return subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-P", "-c", RUNNER, str(path)],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err,
            start_new_session=True,
        )


def gone(pid: int) -> bool:
    """Whether no process `pid` exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False
