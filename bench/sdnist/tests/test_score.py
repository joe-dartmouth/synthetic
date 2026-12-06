"""`bench/sdnist/score.py` under the real SDNist 2.3.0, run by `make sdnist-test`.

Not part of the gate, which never imports SDNist: this runs the script with the interpreter of
`bench/sdnist/.venv` (`make sdnist-env`) on the CRC bundle's own Massachusetts excerpt, scored as
the deidentified file against target `MA`, over the data root `bko.datasets.crc.data_root`
extracts from the verified snapshot under `data/` (ADR `tooling/benchmark-tools-outside-the-lock`).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from bko.datasets.crc import EXCERPTS, data_root
from bko.datasets.fetch import default_data_dir


BENCH = Path(__file__).resolve().parents[1]
PYTHON = BENCH / ".venv" / "bin" / "python"
SCRIPT = BENCH / "score.py"


def test_the_bundles_own_excerpt_scores_offline_into_finite_numbers(tmp_path):
    assert PYTHON.is_file(), "no bench/sdnist/.venv; run make sdnist-env"
    holder = tmp_path / "root"
    root = data_root(default_data_dir(), holder)
    excerpt = EXCERPTS["crc-ma"]
    out = tmp_path / "out" / "sdnist.json"
    out.parent.mkdir()
    argv = [
        str(PYTHON),
        str(SCRIPT),
        "--data",
        str(holder / excerpt.member),
        "--target",
        excerpt.target,
        "--data-root",
        str(root),
        "--out",
        str(out),
    ]
    work = tmp_path / "work"
    work.mkdir()
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        argv,
        cwd=work,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=1200,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    found = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(found, dict)
    assert found
    assert list(found) == sorted(found)
    assert all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        for value in found.values()
    ), found
    assert found["data_description.deid.records"] == 7634
    assert sorted(path.name for path in holder.iterdir()) == [root.name]
    assert not (root / "data.zip").exists()
    assert not (root / "sdnist_data").exists()
    assert sorted(path.name for path in out.parent.iterdir()) == ["sdnist.json"]
    assert list(work.iterdir()) == []
