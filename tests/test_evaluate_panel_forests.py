"""The panel's random-forest and extra-trees rows: a small `panel` run's `-rf` and `-et` scores.

`build` runs `FAST_PANEL`'s small forests (5 trees) over the `MIXED` run and keeps the `-rf` and
`-et` rows of the scores CSV `panel` writes, which `tests/golden/panel/forests.csv` pins. When a
deliberate change moves those bytes, and only then, regenerate the file from the repository root
and review its diff:

uv run --no-sync python -c '
import pathlib; from tests.test_evaluate_panel_forests import build
p = pathlib.Path("tests/golden/panel"); p.mkdir(parents=True, exist_ok=True)
(p / "forests.csv").write_text(build(), encoding="utf-8")' </dev/null
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import pytest

from tests.test_evaluate_panel import MIXED, MIXED_ARMS, folder_and_store, paneled


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

GOLDEN = Path(__file__).parent / "golden" / "panel" / "forests.csv"
FOREST_SUFFIXES = ("-rf", "-et")


class _Caplog(logging.Handler):
    """The part of pytest's `caplog` a run folder's builder uses, as a root-logger handler."""

    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def set_level(self, level: int) -> None:
        logging.getLogger().setLevel(level)

    def clear(self) -> None:
        self.records.clear()


def build() -> str:
    """The header and the `-rf` and `-et` rows of a small `panel` run's scores CSV."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        caplog, logger = _Caplog(), logging.getLogger()
        before = logger.level
        logger.addHandler(caplog)
        try:
            folder, store = folder_and_store(root, caplog, MIXED, MIXED_ARMS)
            code, text = paneled(root, folder, store, experiment=MIXED, arms=MIXED_ARMS)
        finally:
            logger.removeHandler(caplog)
            logger.setLevel(before)
    assert code == 0
    lines = text.splitlines(keepends=True)
    kept = [line for line in lines[1:] if line.split(",")[3].endswith(FOREST_SUFFIXES)]
    assert kept
    return "".join([lines[0], *kept])


def test_panel_forest_rows_equal_golden() -> None:
    assert build() == GOLDEN.read_text(encoding="utf-8")
