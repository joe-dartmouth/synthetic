"""Signalling an attempt child's process group, and waiting for the group to empty.

`bko.evaluate.parallel_attempts` starts each attempt child in a session of its own, so the
child's id is its process group's id and a stop reaches every grandchild through the group.
"""

from __future__ import annotations

import contextlib
import os
import signal
import time
from typing import Final


POLL_SECONDS: Final = 0.05
"""How often a stopped attempt's process group is checked for emptiness."""


def emptied(pgid: int, deadline: float) -> bool:
    """Whether process group `pgid` empties by `deadline`, a `time.monotonic` reading.

    Polls every `POLL_SECONDS`. A grandchild that outlives the child, such as loky's resource
    tracker, which ignores SIGTERM and unlinks the child's leaked semaphores once the child is
    gone, gets until `deadline` to exit. `PermissionError` is read as empty, since macOS answers
    it for a group of only exited processes. On Linux a group holding an unreaped zombie still
    answers `killpg(pgid, 0)`, so there the wait runs to its deadline.
    """
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError, PermissionError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)


def kill_group(pgid: int) -> None:
    """SIGKILL what is left of group `pgid`: while one member lives, no process takes its id."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def signal_group(pid: int, signum: int) -> None:
    """Send `signum` to `pid`'s group, or to the process alone when the group cannot be signalled.

    That is before the child has made its group, or, on macOS (`PermissionError`), when the group
    holds only the exited child.
    """
    try:
        os.killpg(pid, signum)
    except ProcessLookupError, PermissionError:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signum)
