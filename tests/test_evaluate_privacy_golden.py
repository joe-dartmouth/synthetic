"""`python -m bko.evaluate privacy` keeps its CSV's bytes: `tests/golden/privacy/privacy.csv`.

`build` stores a small two-holdout family, `real` beside `smote` and `none`, which adds no rows,
and renders its `privacy` CSV. When a deliberate change moves those bytes, and only then,
regenerate the file from the repository root and review its diff:

uv run --no-sync python -c '
from tests.test_evaluate_privacy_golden import GOLDEN, build
GOLDEN.write_text(build(), encoding="utf-8")' </dev/null
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Final

import pytest

import bko.evaluate.reference as reference_module
from bko.evaluate.experiment import REAL_ARM
from tests._membership_fixtures import privacy, stored


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

GOLDEN: Final = Path(__file__).parent / "golden" / "privacy" / "privacy.csv"


class _Records(logging.Handler):
    """The part of pytest's `caplog` that `stored` uses, for a run outside a test."""

    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def set_level(self, level: int) -> None:
        logging.getLogger().setLevel(level)

    def clear(self) -> None:
        self.records.clear()


def build(flags: tuple[str, ...] = ()) -> str:
    """The `privacy` CSV of `PRIVATE`'s two holdouts, read against `real` with `flags`."""
    root = logging.getLogger()
    level, records = root.level, _Records()
    root.addHandler(records)
    try:
        with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                reference_module, "REFERENCE", {**reference_module.REFERENCE, "e1": REAL_ARM}
            )
            tmp_path = Path(folder)
            _, store = stored(tmp_path, records)
            code, text = privacy(tmp_path, store, flags=flags)
    finally:
        root.removeHandler(records)
        root.setLevel(level)
    if code != 0:
        raise AssertionError(f"privacy exited {code}")
    return text


@pytest.mark.parametrize("flags", [(), ("--distance-threads", "3")])
def test_privacy_csv_equals_golden(flags: tuple[str, ...]):
    assert build(flags) == GOLDEN.read_text(encoding="utf-8")
