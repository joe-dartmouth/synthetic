"""Stop a queue's running jobs: signal each job's process group, and name what ended a job.

While a run lasts on the main thread, `stopping` turns each of `stopping.SIGNALS` into a call
naming the signal, which the runner records and turns into its stop. `halt` sends SIGTERM to every
running job's process group, waits up to the grace on the injected clock, then sends SIGKILL to
every group whether its leader still runs or not, so a descendant that outlived SIGTERM dies too;
`kill_group` kills a job's group once its leader exits, as `bko.core.child` does. A group already
gone, or one whose only member is an unreaped leader (`EPERM` on macOS), is no error (ADR
`tooling/run-queue`).
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import threading
from collections.abc import Callable, Collection, Generator
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Final

from bko.evaluate.queue_jobs import Job
from bko.evaluate.stopping import SIGNALS


GRACE_SECONDS: Final = 30
"""How long a stop waits after SIGTERM before SIGKILL."""

POLL_SECONDS: Final = 0.05
"""How often the runner looks for an exited job."""


@dataclass(slots=True)
class Running:
    """A started job: its process, stage, start time on the clock, and the signals a stop sent."""

    job: Job
    process: subprocess.Popen[bytes]
    directory: Path
    since: float
    sent: list[str] = field(default_factory=list)


def signal_name(code: int) -> str:
    """The name of the signal a negative exit `code` reports, or its number when it has none."""
    try:
        return signal.Signals(-code).name
    except ValueError:
        return str(-code)


def kill_group(pid: int, number: signal.Signals = signal.SIGKILL) -> None:
    """Send `number` to the process group `pid`; a group gone or not signallable is no error."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, number)


def send(item: Running, number: signal.Signals) -> None:
    """Send `number` to `item`'s process group and record it."""
    kill_group(item.process.pid, number)
    item.sent.append(number.name)


def halt(
    running: Collection[Running],
    *,
    grace: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> None:
    """SIGTERM every group, wait up to `grace`, then SIGKILL every group and wait for each leader.

    SIGKILL is recorded in a job's `sent` only when its leader outlived the grace.
    """
    for item in running:
        send(item, signal.SIGTERM)
    deadline = clock() + grace
    while clock() < deadline and any(item.process.poll() is None for item in running):
        sleep(POLL_SECONDS)
    for item in running:
        if item.process.poll() is None:
            send(item, signal.SIGKILL)
        else:
            kill_group(item.process.pid)
        item.process.wait()


@contextlib.contextmanager
def stopping(stop: Callable[[str], None]) -> Generator[None]:
    """Call `stop` with the signal's name on each of `SIGNALS` while the body runs.

    It restores the handlers it found afterwards. Off the main thread, where no handler can be
    set, it changes nothing.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handle(number: int, frame: FrameType | None) -> None:
        del frame
        stop(signal.Signals(number).name)

    previous = {number: signal.signal(number, handle) for number in SIGNALS}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
