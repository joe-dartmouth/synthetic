"""`bench/arf/fit.py` under the real arfpy, run by `make arf-test`.

Not part of the gate, which never imports arfpy: this drives the script through the in-lock
runner, `bko.baselines.bench`, with the interpreter of `bench/arf/.venv` (`make arf-env`), on the
common split every comparator is tested on (ADR `research/tree-ensemble-comparators`).
"""

from __future__ import annotations

from pathlib import Path

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.request import Method
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


PYTHON = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"

LOCK = Path(__file__).resolve().parents[1] / "upstream.lock"


def fill() -> tuple[bytes, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, as CSV bytes, and its fit records."""
    train, request = common_split()
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        baseline = bench_method(BENCH[Method.ARF])(train, request)
    finally:
        FIT_SINK.reset(token)
    added = baseline.added
    assert list(added.columns) == EVALUATION_COLUMNS
    assert cells_of(added) == QUOTA
    return added.to_csv().encode(), records


def test_a_real_fit_fills_the_quota_and_one_seed_gives_equal_bytes():
    assert PYTHON.is_file(), "no bench/arf/.venv; run make arf-env"
    first, [record] = fill()
    second, _ = fill()
    assert first == second
    assert record["device"] == "cpu"
    url, commit = LOCK.read_text(encoding="utf-8").split()
    assert record["implementation"] == (
        f"arfpy {url}@{commit}, forge's truncnorm drawn by fit.py's _point_mass"
    )
    assert record["error"] is None
    assert record["kept_rows"] == sum(QUOTA.values())
