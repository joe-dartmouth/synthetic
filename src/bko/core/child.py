"""Child processes run in their own process group, with only the environment they are given.

`run` runs a script to its end and `Session` holds a long-lived child that answers commands on
stdin with JSON events on a private pipe. Either kills the child's whole process group when it
runs past its timeout or the caller stops on any exception, and `Session.kill` kills the group
even after a clean exit, so no grandchild outlives it. `child_environment` builds an environment
of `PATH`, `HOME` and the variables a caller names, so no credential reaches a child, and
`exit_status` names a status, a signal for a negative one.
ADR `tooling/benchmark-tools-outside-the-lock` records why the tools run this way.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import selectors
import signal
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Final, Self


logger = logging.getLogger(__name__)

TAIL: Final = 20
"""The most lines of a child's output an error names."""

GRACE_SECONDS: Final = 10.0
"""How long a killed child's pipes may stay open before its output so far is taken as is."""

THREADS: Final[Mapping[str, str]] = {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
"""The thread caps a benchmark reading's script gets."""

EVENT_FD: Final = "BKO_EVENT_FD"
"""The variable that names the descriptor a `Session`'s child writes its events to."""

CHUNK: Final = 1 << 16
"""Bytes read from the event pipe, or from the end of a log, at a time."""


class ChildError(Exception):
    """A child broke its protocol: it closed its event stream, wrote a malformed event or exited.

    Its process group is killed before this is raised.
    """


class ChildTimeoutError(ChildError):
    """A child ran past its timeout; its process group was killed.

    Attributes:
        seconds: The timeout it ran past.
        stdout: What it wrote to stdout before it was stopped; empty for a `Session`.
        stderr: What it wrote to stderr before it was stopped; empty for a `Session`.
    """

    def __init__(self, message: str, *, seconds: float, stdout: str = "", stderr: str = "") -> None:
        """Hold the message, the timeout and the output so far."""
        super().__init__(message)
        self.seconds, self.stdout, self.stderr = seconds, stdout, stderr


def child_environment(extra: Mapping[str, str]) -> dict[str, str]:
    """`PATH` and `HOME` from this process's environment, then `extra`; no other variable."""
    kept = {name: os.environ[name] for name in ("PATH", "HOME") if name in os.environ}
    return kept | dict(extra)


def thread_caps(threads: int) -> dict[str, str]:
    """`THREADS`' variables, OpenBLAS's and MKL's, each set to `threads`."""
    names = (*THREADS, "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return dict.fromkeys(names, str(threads))


def run(
    argv: Sequence[str], *, env: Mapping[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run `argv` in a new session with no stdin, its stdout and stderr captured as text.

    Any other exception, a `KeyboardInterrupt` among them, kills the group before it goes on.

    Raises:
        ChildTimeoutError: If it runs longer than `timeout`, with its output so far; its whole
            process group is killed first.
    """
    with subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(env),
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            stdout, stderr = _stopped(process)
            msg = f"{argv[0]} ran longer than {timeout:g} s"
            raise ChildTimeoutError(msg, seconds=timeout, stdout=stdout, stderr=stderr) from None
        except BaseException:
            _stopped(process)
            raise
    return subprocess.CompletedProcess(list(argv), process.returncode, stdout, stderr)


def exit_status(code: int | None) -> str:
    """`code` as words: `exit status N`, the signal's name for a negative one."""
    if code is None:
        return "no exit status yet"
    if code < 0:
        with contextlib.suppress(ValueError):
            return f"signal {signal.Signals(-code).name} (exit status {code})"
    return f"exit status {code}"


def _stopped(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Kill `process`'s group and return its output so far, waiting at most `GRACE_SECONDS`."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    try:
        return process.communicate(timeout=GRACE_SECONDS)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        return _text(exc.stdout), _text(exc.stderr)


def _text(value: str | bytes | None) -> str:
    """`value` as text: `TimeoutExpired` holds the partial output as bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def tail(text: str | None) -> str:
    """The last `TAIL` lines of `text`."""
    return "\n".join((text or "").splitlines()[-TAIL:])


class Session:
    """A long-lived child in its own process group, answering commands with JSON events.

    Its stdin is a pipe that takes one JSON command per line, and its events come back one JSON
    object per line on a second pipe, whose descriptor number it gets in `EVENT_FD`. Its stdout
    and stderr go to the file `log`, so however much it prints, no event is held up behind it.
    Any failure kills its whole process group.
    """

    def __init__(self, argv: Sequence[str], *, env: Mapping[str, str], log: Path) -> None:
        """Start `argv` with `env`, plus `EVENT_FD`, its output appended to `log`.

        Raises:
            OSError: If it cannot start.
        """
        self.log = log
        read, write = os.pipe()
        try:
            with log.open("ab") as handle:
                self._process: subprocess.Popen[bytes] = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
                    list(argv),
                    stdin=subprocess.PIPE,
                    stdout=handle,
                    stderr=handle,
                    env={**env, EVENT_FD: str(write)},
                    pass_fds=(write,),
                    start_new_session=True,
                )
        except BaseException:
            os.close(read)
            raise
        finally:
            os.close(write)
        self._events: int | None = read
        self._buffer = b""

    def __enter__(self) -> Self:
        """The session."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Kill the child's group if it is still running, and close the pipes."""
        self.kill()

    def event(self, timeout: float) -> Mapping[str, object]:
        """The next event: one JSON object, read within `timeout` seconds.

        Raises:
            ChildTimeoutError: If no whole line arrives in time.
            ChildError: If the stream ends first or is already closed, or the line is not a JSON
                object.
        """
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buffer:
            if self._events is None:
                self.kill()
                msg = f"the event stream is closed\n{self.log_tail()}"
                raise ChildError(msg)
            left = deadline - time.monotonic()
            if left <= 0:
                self.kill()
                msg = f"no event within {timeout:g} s\n{self.log_tail()}"
                raise ChildTimeoutError(msg, seconds=timeout)
            with selectors.DefaultSelector() as selector:
                selector.register(self._events, selectors.EVENT_READ)
                if not selector.select(left):
                    continue
            chunk = os.read(self._events, CHUNK)
            if not chunk:
                code = self._ended()
                msg = f"the event stream ended, {exit_status(code)}\n{self.log_tail()}"
                raise ChildError(msg)
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        try:
            found = json.loads(line)
        except ValueError, RecursionError:
            found = None
        if not isinstance(found, dict):
            self.kill()
            msg = f"a malformed event {line[:200]!r}\n{self.log_tail()}"
            raise ChildError(msg)
        return found

    def send(self, command: Mapping[str, object]) -> None:
        """Write `command` as one JSON line to the child's stdin.

        Raises:
            ChildError: If the child no longer reads its stdin.
        """
        stdin = self._stdin()
        try:
            stdin.write(json.dumps(command).encode() + b"\n")
            stdin.flush()
        except (OSError, ValueError) as exc:
            code = self._ended()
            msg = f"the child stopped reading commands, {exit_status(code)}: {exc}"
            raise ChildError(f"{msg}\n{self.log_tail()}") from exc

    def close(self, timeout: float) -> int:
        """Close the child's stdin and return its exit status, waiting at most `timeout` seconds.

        Raises:
            ChildTimeoutError: If it has not exited in time; its group is killed.
        """
        with contextlib.suppress(OSError, ValueError):
            self._stdin().close()
        try:
            code = self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            msg = f"the child did not exit within {timeout:g} s\n{self.log_tail()}"
            raise ChildTimeoutError(msg, seconds=timeout) from None
        self._close_events()
        return code

    def kill(self) -> None:
        """Kill the child's process group, and close the pipes.

        The group is killed even when the child has exited, so a grandchild it left running dies
        too; a group already gone is no error. A child that outlives `GRACE_SECONDS` after the
        kill is logged as a WARNING.
        """
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._process.pid, signal.SIGKILL)
        if self._process.poll() is None:
            try:
                self._process.wait(timeout=GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "child pid=%d still runs %g s after SIGKILL", self._process.pid, GRACE_SECONDS
                )
        with contextlib.suppress(OSError, ValueError):
            self._stdin().close()
        self._close_events()

    def log_tail(self) -> str:
        """The last `TAIL` lines of the child's log, read from its end."""
        try:
            with self.log.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - CHUNK))
                text = handle.read().decode("utf-8", errors="replace")
        except OSError as exc:
            return f"log {self.log} unread: {exc}"
        return f"log {self.log}:\n{tail(text)}"

    def _stdin(self) -> IO[bytes]:
        stdin = self._process.stdin
        if stdin is None:
            msg = "the child has no stdin pipe"
            raise ChildError(msg)
        return stdin

    def _ended(self) -> int | None:
        """The child's exit status once it exits, at most `GRACE_SECONDS` on; its group killed.

        None if it had not exited by then.
        """
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=GRACE_SECONDS)
        code = self._process.returncode
        self.kill()
        return code

    def _close_events(self) -> None:
        if self._events is not None:
            os.close(self._events)
            self._events = None
