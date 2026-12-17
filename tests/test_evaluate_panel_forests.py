"""The panel's random-forest and extra-trees rows: a small `panel` run's `-rf` and `-et` scores.

`build` runs `FAST_PANEL`'s small forests (5 trees) over the `MIXED` run and keeps the `-rf` and
`-et` rows of the scores CSV `panel` writes, which `tests/golden/panel/forests.csv` pins at one
forest fit thread and at several. When a deliberate change moves those bytes, and only then,
regenerate the file from the repository root and review its diff:

uv run --no-sync python -c '
from tests.test_evaluate_panel_forests import GOLDEN, build
GOLDEN.parent.mkdir(parents=True, exist_ok=True)
GOLDEN.write_text(build(), encoding="utf-8")' </dev/null
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Final

import pytest

from tests._caplog_fixtures import Records
from tests.test_evaluate_panel import MIXED, MIXED_ARMS, folder_and_store, paneled


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

GOLDEN: Final = Path(__file__).parent / "golden" / "panel" / "forests.csv"
FOREST_SUFFIXES: Final = ("-rf", "-et")


def build(flags: tuple[str, ...] = ()) -> str:
    """The header and the `-rf` and `-et` rows of a small `panel` run's scores CSV, at `flags`."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        caplog, logger = Records(), logging.getLogger()
        before = logger.level
        logger.addHandler(caplog)
        try:
            folder, store = folder_and_store(root, caplog, MIXED, MIXED_ARMS)
            code, text = paneled(
                root, folder, store, experiment=MIXED, arms=MIXED_ARMS, flags=flags
            )
        finally:
            logger.removeHandler(caplog)
            logger.setLevel(before)
    if code != 0:
        raise AssertionError(f"panel exited {code}")
    lines = text.splitlines(keepends=True)
    kept = [line for line in lines[1:] if line.split(",")[3].endswith(FOREST_SUFFIXES)]
    assert kept
    return "".join([lines[0], *kept])


@pytest.mark.parametrize("flags", [(), ("--forest-threads", "3")])
def test_panel_forest_rows_equal_golden(flags: tuple[str, ...]) -> None:
    assert build(flags) == GOLDEN.read_text(encoding="utf-8")
