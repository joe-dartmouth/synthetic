"""Signalling an attempt child's process group, and waiting for the group to empty.

`bko.evaluate.parallel_attempts` starts each attempt child in a session of its own, so the
child's id is its process group's id and a stop reaches every grandchild through the group.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Final


POLL_SECONDS: Final = 0.05
"""How often a stopped attempt's process group is checked for emptiness."""


def emptied(pgid: int, seconds: float) -> None:
    """Wait up to `seconds` for process group `pgid` to empty, polling every `POLL_SECONDS`.

    A grandchild that outlives the child, such as loky's resource tracker, which ignores SIGTERM
    and unlinks the child's leaked semaphores once the child is gone, gets that long to exit. On
    macOS a group of only exited processes raises `PermissionError`.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError, PermissionError:
            return
        time.sleep(POLL_SECONDS)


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
