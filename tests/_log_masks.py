"""Log messages masked so two runs' logs compare: volatile lines dropped, times and pids masked.

`python -m tests._log_masks A B` writes the unified diff of two log files' masked messages, each
line's timestamp, level and logger prefix stripped, for a pilot run's PR body to show how its log
differs from the run it repeats.
"""

from __future__ import annotations

import difflib
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final


DROPPED: Final = (
    "versions ",
    "runtime ",
    "privacy progress ",
    "release cache ",
    "parallel ",
    "stopped ",
    "fit memo ",
    "panel reading ",
    "panel reused ",
    "panel computed ",
    "panel reuse ",
    "panel canary ",
)
"""The prefixes of messages that differ between runs of the same code and inputs."""

VOLATILE: Final = re.compile(r"\b(seconds|elapsed|started_utc|retrieved_at|pid)=\S+")
"""A field whose value is a time or a process id; `retrieved_at` is a fetch's clock time."""

PREFIX: Final = re.compile(r"^\S+ \S+ [A-Z]+ \S+: ")
"""A log file line's `asctime levelname name: ` prefix."""


def masked(messages: Iterable[str], root: Path | str | None = None) -> list[str]:
    """`messages` less the `DROPPED` ones, `VOLATILE` fields as `X`, and `root` as `<root>`."""
    kept = []
    for message in messages:
        if message.startswith(DROPPED):
            continue
        line = VOLATILE.sub(r"\1=X", message)
        if root is not None:
            line = line.replace(str(root), "<root>")
        kept.append(line)
    return kept


def _messages(path: Path) -> list[str]:
    """Each line of the log file at `path` with its prefix stripped."""
    return [PREFIX.sub("", line) for line in path.read_text(encoding="utf-8").splitlines()]


def main(argv: Sequence[str]) -> int:
    """Write the unified diff of the two log files `argv` names; return 0."""
    first, second = (Path(arg) for arg in argv)
    diff = difflib.unified_diff(
        masked(_messages(first)),
        masked(_messages(second)),
        fromfile=str(first),
        tofile=str(second),
        lineterm="",
    )
    sys.stdout.writelines(f"{line}\n" for line in diff)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
