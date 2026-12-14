"""What the benchmark readings share: the bench directory, the script runner and the metric map.

`syntheval_reading` and `sdnist_reading` each run a `score.py` in an environment built outside
the lock (ADR `tooling/benchmark-tools-outside-the-lock`) and read back the JSON object of metric
name to value it writes. This module runs the script in its own process group, stops the whole
group at `TIMEOUT_SECONDS`, and checks the map's shape; each reading keeps its own value rule.
"""

from __future__ import annotations

import json
import os  # ruff: ignore[unused-import]  (a caller patches `os.killpg` through this module)
import signal  # ruff: ignore[unused-import]  (and reads the signal it sends through it)
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from bko.core import child
from bko.core.child import THREADS, ChildTimeoutError, child_environment, tail
from bko.datasets.fetch import default_data_dir
from bko.datasets.synthea_run import CHILD_ENVIRONMENT
from bko.evaluate.errors import EvaluationError


type Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]
"""What runs the script: its argv in, the finished process, with its stderr text, out."""

TAIL: Final = child.TAIL
"""The most lines of each of the script's stdout and stderr a failure names."""

TIMEOUT_SECONDS: Final = 3600.0
"""The longest one fill's script may run before the reading stops it."""


class ScriptTimeoutError(EvaluationError):
    """A script ran past its timeout; its process group was killed.

    Attributes:
        tool: The benchmark's name, as messages give it.
        seconds: The timeout it ran past.
        stdout: What it wrote to stdout before it was stopped.
        stderr: What it wrote to stderr before it was stopped.
    """

    def __init__(self, tool: str, seconds: float, stdout: str, stderr: str) -> None:
        """Hold the tool, the timeout and the output so far; the message names all three."""
        self.tool, self.seconds, self.stdout, self.stderr = tool, seconds, stdout, stderr
        super().__init__(self.message())

    def message(self, where: str | None = None) -> str:
        """The timeout, on `where` when given, then the last `TAIL` lines of each stream."""
        on = "" if where is None else f" on {where}"
        head = f"the {self.tool} script ran longer than {self.seconds:g} s{on}"
        return f"{head}\nstdout:\n{tail(self.stdout)}\nstderr:\n{tail(self.stderr)}"


def bench_dir(name: str) -> Path:
    """`bench/<name>/` at the root of the checkout this package runs from.

    Raises:
        UnavailableError: As `default_data_dir`, outside a checkout.
    """
    return default_data_dir().parent / "bench" / name


def run_script(
    argv: Sequence[str], *, tool: str, timeout: float = TIMEOUT_SECONDS
) -> subprocess.CompletedProcess[str]:
    """Run `argv` through `bko.core.child.run`, its stdout and stderr captured as text.

    The script gets `PATH`, `HOME`, the locale variables and `THREADS` only, so no credential
    reaches it. Past `timeout` its whole process group is killed, so no grandchild outlives it.

    Raises:
        ScriptTimeoutError: If it runs longer than `timeout`, with its output so far.
    """
    env = child_environment({**CHILD_ENVIRONMENT, **THREADS})
    try:
        return child.run(argv, env=env, timeout=timeout)
    except ChildTimeoutError as exc:
        raise ScriptTimeoutError(tool, timeout, exc.stdout, exc.stderr) from None


def scored(
    runner: Runner,
    argv: Sequence[str],
    path: Path,
    *,
    tool: str,
    where: str,
    valid: Callable[[object], bool],
    allow_empty: bool = True,
) -> dict[str, object]:
    """Run `argv` through `runner` and return the JSON object it wrote to `path`.

    Raises:
        EvaluationError: If the script runs past its timeout, with its output so far, or exits
            non-zero, with the last `TAIL` lines of its stdout and its stderr, each on `where`;
            or if `path` holds no JSON object whose every value `valid` accepts, or, unless
            `allow_empty`, an empty one.
    """
    try:
        done = runner(argv)
    except ScriptTimeoutError as exc:
        raise EvaluationError(exc.message(where)) from exc
    if done.returncode != 0:
        msg = f"the {tool} script exited {done.returncode} on {where}"
        msg += f"\nstdout:\n{tail(done.stdout)}\nstderr:\n{tail(done.stderr)}"
        raise EvaluationError(msg)
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"the {tool} script wrote no readable metrics on {where}: {exc}"
        raise EvaluationError(msg) from exc
    if (
        not isinstance(found, dict)
        or (not found and not allow_empty)
        or not all(valid(value) for value in found.values())
    ):
        msg = f"the {tool} script's metrics on {where} are not names to numbers: {found!r}"
        raise EvaluationError(msg)
    return {str(name): value for name, value in found.items()}
