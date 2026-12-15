"""Fakes for `bko.baselines.bench`: a child that answers draws from the training rows.

`FakeTool` stands in for `Session` as the runner's spawn, so the quota, rejection, shortfall and
contract checks run in the lock as they do for a real tool, and no bench environment is needed.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from bko.baselines.bench import FIT_SINK, BenchSpec, bench_method
from bko.baselines.bench_given import Given
from bko.baselines.request import Request
from bko.datasets.sources import Source
from bko.datasets.uci import UCI_FRAME
from tests._baselines_fixtures import QUOTA, full_records


TRAIN = full_records()

REQUEST = Request(quota=QUOTA, seed=3, frame=UCI_FRAME)

SPEC = BenchSpec("fake", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400)
"""A CPU tool asked for 40 rows a draw, at most 400 rows a fill."""

CHILD_PROVENANCE: Mapping[str, object] = {
    "implementation": "fake 1.0",
    "freeze_sha256": "f" * 64,
    "gpu": None,
    "driver": None,
    "cuda": None,
    "torch": None,
    "versions": {"python": "3.12.0"},
    "settings": {},
}
"""What a tool's provenance file holds, less its device, which the fake copies from its argv."""

LOG_TEXT = "step 1 of 2\nstep 2 of 2\n"
"""What each fake child writes to its log as it starts."""

SCRIPT = b"# a fake fit.py\n"
"""The bytes of each fake tool's `fit.py`."""

type Answer = Callable[[pd.DataFrame, int, Given | None], pd.DataFrame]
"""The rows a fake tool writes for a draw: the training rows, the rows asked and the `given`."""


def cycling() -> Answer:
    """Answer each draw with the next training rows in order, wrapping round."""
    offset = [0]

    def answer(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
        picks = [(offset[0] + i) % len(train) for i in range(n)]
        offset[0] += n
        return train.iloc[picks]

    return answer


def matching(train: pd.DataFrame, given: Given) -> pd.Series:
    """Whether each training row meets every condition of `given`."""
    keep = pd.Series(True, index=train.index)
    for column, condition in given.items():
        if "in" in condition:
            keep &= train[column].isin(list(condition["in"]))
        else:
            low, high = condition["range"]
            keep &= train[column].between(low, high)
    return keep


class FakeTool:
    """Stands in for `Session` as the runner's spawn: records each child and what it was told."""

    def __init__(
        self,
        answer: Answer | None = None,
        *,
        fit_error: Exception | None = None,
        draw_error: Exception | None = None,
        wrong_sha256: bool = False,
        probe: int = 0,
        exit_code: int = 0,
        dropped: object = None,
    ) -> None:
        self.answer = answer or cycling()
        self.fit_error, self.draw_error = fit_error, draw_error
        self.wrong_sha256, self.probe, self.exit_code = wrong_sha256, probe, exit_code
        self.dropped = dropped
        self.spawned: list[tuple[list[str], dict[str, str], Path]] = []
        self.commands: list[dict[str, Any]] = []
        self.timeouts: list[float] = []
        self.killed = 0
        self.files: dict[str, str] = {}

    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], log: Path) -> FakeChild:
        self.spawned.append((list(argv), dict(env), log))
        with log.open("a", encoding="utf-8") as handle:
            handle.write(LOG_TEXT)
        return FakeChild(self, list(argv))


def flag(argv: Sequence[str], name: str) -> str:
    """The value after `name` in `argv`."""
    return argv[list(argv).index(name) + 1]


class FakeChild:
    """One fake child: `ready` once, then a `drawn` event per command, from the training rows."""

    def __init__(self, tool: FakeTool, argv: list[str]) -> None:
        self.tool, self.argv = tool, argv
        self.probing = "--probe" in argv
        self.started = False
        self.pending: list[Mapping[str, object]] = []
        if not self.probing:
            self.train = pd.read_csv(flag(argv, "--train"))
            for name in ("--train", "--schema", "--parameters"):
                tool.files[name] = Path(flag(argv, name)).read_text(encoding="utf-8")

    def event(self, timeout: float) -> Mapping[str, object]:
        self.tool.timeouts.append(timeout)
        if not self.started:
            self.started = True
            if self.tool.fit_error is not None:
                raise self.tool.fit_error
            return {"event": "ready", "fit_seconds": 2.5}
        if self.tool.draw_error is not None:
            raise self.tool.draw_error
        return self.pending.pop(0)

    def send(self, command: Mapping[str, object]) -> None:
        self.tool.commands.append(dict(command))
        given = command.get("given")
        asked = int(str(command["draw"]))
        rows = self.tool.answer(self.train, asked, given if isinstance(given, dict) else None)
        text = rows.to_csv(index=False)
        Path(str(command["out"])).write_text(text, encoding="utf-8")
        sha256 = "0" * 64 if self.tool.wrong_sha256 else hashlib.sha256(text.encode()).hexdigest()
        event: dict[str, object] = {"event": "drawn", "rows": len(rows), "sha256": sha256}
        if self.tool.dropped is not None:
            event["dropped"] = self.tool.dropped
        self.pending.append(event)

    def close(self, timeout: float) -> int:
        if self.probing:
            return self.tool.probe
        provenance = {**CHILD_PROVENANCE, "device": flag(self.argv, "--device")}
        Path(flag(self.argv, "--provenance")).write_text(json.dumps(provenance), encoding="utf-8")
        return self.tool.exit_code

    def kill(self) -> None:
        self.tool.killed += 1


def bench_root(tmp_path: Path, tool: str = "fake") -> Path:
    """A `bench/` root holding `<tool>/requirements.txt`, a `fit.py` of `SCRIPT` and an empty
    `.venv/bin/python`, which a fake child never runs."""
    root = tmp_path / "bench"
    (root / tool / ".venv" / "bin").mkdir(parents=True)
    (root / tool / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    (root / tool / "fit.py").write_bytes(SCRIPT)
    (root / tool / "requirements.txt").write_text("numpy==2.0.0\n", encoding="utf-8")
    return root


@contextmanager
def fits() -> Generator[list[Mapping[str, object]]]:
    """Collect every record the runner passes to `FIT_SINK` while the body runs."""
    found: list[Mapping[str, object]] = []
    token = FIT_SINK.set(found.append)
    try:
        yield found
    finally:
        FIT_SINK.reset(token)


def runner(tmp_path: Path, tool: FakeTool, spec: BenchSpec = SPEC, **kwargs: Any):
    return bench_method(spec, spawn=tool, root=bench_root(tmp_path, spec.tool), **kwargs)


WEIGHTS = b"weights bytes"


def weights(data: bytes = WEIGHTS) -> Source:
    return Source(
        name="fake-weights",
        url="https://example.org/org/model/resolve/0123abcd/model.bin",
        filename="model.bin",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        agreement=None,
    )


def opener(data: bytes) -> Callable[[str, float], io.BytesIO]:
    def open_url(url: str, timeout: float) -> io.BytesIO:
        return io.BytesIO(data)

    return open_url
