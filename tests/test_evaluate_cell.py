"""`python -m bko.evaluate cell`: the removed cell read from a training split's counts alone.

The records are planted: every cell of the toy frame's grid is given the training count a test
names, and no test reads `data/`. `tests/test_evaluate_confirmatory_cells_pinned.py` holds the
command's output on the pinned datasets.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

import bko.evaluate.cell as cell_module
from bko.datasets.cells import LABEL, counts_by_cell
from bko.datasets.fetch import default_data_dir
from bko.datasets.frames import digest
from bko.datasets.split import SPLIT_SEED, held_out_count, split
from bko.evaluate.__main__ import main
from bko.evaluate.cell import removed_cell, thin_fraction
from bko.evaluate.context import Context
from bko.evaluate.data import Data, Dataset
from tests._frame_fixtures import TOY


GRID = TOY.cell_axes.grid(TOY.label_codes)
AGES = {"<45": 35, "45-69": 50, ">=70": 75}
LARGEST = ("45-69", "male", 1)

PLANTED = {
    **{key: 63 if key[2] else 101 for key in GRID},
    (">=70", "male", 0): 500,
    LARGEST: 420,
}
"""Each cell's training count: `LARGEST` leads the label-1 cells, a label-0 cell leads them all, and
every cell passes the count filter."""


def _total(train: int) -> int:
    """The least cell size whose split leaves `train` training records."""
    return next(n for n in range(2 * train + 2) if n - held_out_count(n) == train)


def _records(counts: Mapping[tuple[str, str, int], int]) -> pd.DataFrame:
    """Records whose training split at any seed holds `counts` in each cell."""
    rows = [
        {"age": AGES[band], "sex": int(sex == "male"), "level": 1.5, LABEL: label}
        for (band, sex, label), train in counts.items()
        for _ in range(_total(train))
    ]
    frame = pd.DataFrame(rows).astype(dict(TOY.dtypes))
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="record_id")
    return frame


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    counts: Mapping[tuple[str, str, int], int],
) -> tuple[int, str, pd.DataFrame]:
    """The command's exit code and output over `counts`, with the records it read."""
    records = _records(counts)
    data = Data(records, TOY, (), "toy", None)
    monkeypatch.setattr(cell_module, "load", lambda *_: data)
    out = io.StringIO()
    code = main(["cell", "uci", "--data-dir", str(tmp_path)], out=out)
    assert list(tmp_path.iterdir()) == []
    return code, out.getvalue(), records


def _row(text: str) -> dict[str, str]:
    [row] = csv.DictReader(io.StringIO(text))
    return row


@pytest.mark.parametrize("given", [True, False])
def test_the_command_loads_its_dataset_from_its_data_root_through_its_context(
    monkeypatch, tmp_path, given
):
    """`--data-dir` is resolved against the working directory; without it, the repository's."""
    calls: list[tuple[Dataset, Path, Context]] = []
    data = Data(_records(PLANTED), TOY, (), "toy", None)

    def recorded(dataset: Dataset, data_dir: Path, context: Context) -> Data:
        calls.append((dataset, data_dir, context))
        return data

    monkeypatch.setattr(cell_module, "load", recorded)
    monkeypatch.chdir(tmp_path)
    context = Context(catalog={})
    argv = ["cell", "nhamcs", *(["--data-dir", "root"] if given else [])]
    out = io.StringIO()
    assert main(argv, context=context, out=out) == 0
    assert _row(out.getvalue())["dataset"] == "nhamcs"
    [(dataset, root, passed)] = calls
    assert dataset is Dataset.NHAMCS
    assert root == ((tmp_path / "root").resolve() if given else default_data_dir())
    assert passed is context


def test_the_command_logs_its_versions_split_cells_and_result(monkeypatch, tmp_path, caplog):
    """Each label-1 cell's count and verdict, in grid order, then the row it prints."""
    caplog.set_level(logging.INFO)
    planted = {**PLANTED, ("<45", "female", 1): 49}
    _, text, records = _run(monkeypatch, tmp_path, planted)
    parts = split(records, seed=SPLIT_SEED, axes=TOY.cell_axes)
    assert [m.partition(" ")[0] for m in caplog.messages[:2]] == ["versions", "split"]
    assert caplog.messages[1] == (
        f"split seed=0 train={len(parts.train)} test={len(parts.test)} "
        f"fingerprint={parts.fingerprint}"
    )
    positives = [key for key in GRID if key[2]]
    assert len(positives) == 6
    assert caplog.messages[2:] == [
        *(
            f"cell candidate dataset=uci cell={'/'.join(map(str, key))} count={planted[key]} "
            f"filter={'fail' if planted[key] == 49 else 'pass'}"
            for key in positives
        ),
        (
            "cell dataset=uci cell=45-69/male/1 count=420 thin_fraction=0.953 "
            f"cutoff={_row(text)['cutoff']}"
        ),
    ]


def test_an_excluded_dataset_logs_each_rejection_and_no_cell(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    assert _run(monkeypatch, tmp_path, {**PLANTED, ("<45", "female", 0): 19})[:2] == (2, "")
    cells = [m for m in caplog.messages if m.startswith("cell ")]
    assert len(cells) == 6
    assert all(m.startswith("cell candidate ") and m.endswith(" filter=fail") for m in cells)


def test_the_command_prints_the_largest_label_1_cell(monkeypatch, tmp_path):
    code, text, records = _run(monkeypatch, tmp_path, PLANTED)
    assert code == 0
    train = split(records, seed=SPLIT_SEED, axes=TOY.cell_axes).train
    assert counts_by_cell(train, axes=TOY.cell_axes) == PLANTED
    positives, negatives = 5 * 63 + 420, 5 * 101 + 500
    assert text == (
        "dataset,age_band,sex,target,count,thin_fraction,cutoff,train_sha256\n"
        f"uci,45-69,male,1,420,0.953,{positives / (positives + negatives):.4f},{digest(train)}\n"
    )


def test_the_cutoff_is_the_training_splits_prevalence(monkeypatch, tmp_path):
    """The per-cell rounding makes the prevalence over all records another 4-decimal figure."""
    counts = {key: 22 if key[2] else 21 for key in GRID}
    counts[LARGEST] = 60
    _, text, records = _run(monkeypatch, tmp_path, counts)
    train = split(records, seed=SPLIT_SEED, axes=TOY.cell_axes).train
    assert f"{records[LABEL].mean():.4f}" != f"{train[LABEL].mean():.4f}"
    assert _row(text)["cutoff"] == f"{(5 * 22 + 60) / (5 * 22 + 60 + 6 * 21):.4f}"


def test_a_tie_goes_to_the_first_cell_in_grid_order(monkeypatch, tmp_path):
    tied = {**PLANTED, ("<45", "male", 1): 420, (">=70", "female", 1): 420}
    _, text, _ = _run(monkeypatch, tmp_path, tied)
    row = _row(text)
    assert (row["age_band"], row["sex"], row["target"]) == ("<45", "male", "1")


@pytest.mark.parametrize("short", [("<45", "female", 0), (">=70", "male", 1)])
def test_every_other_cell_needs_20(monkeypatch, tmp_path, caplog, short):
    code, text, _ = _run(monkeypatch, tmp_path, {**PLANTED, short: 20})
    assert (code, _row(text)["count"]) == (0, "420")
    caplog.clear()
    assert _run(monkeypatch, tmp_path, {**PLANTED, short: 19})[:2] == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        (
            "dataset uci is excluded: no label-1 cell passes the count filter; training cells "
            f"below 20 records: {'/'.join(map(str, short))} count=19"
        )
    ]


def test_the_exclusion_names_each_cell_below_20_and_no_other(monkeypatch, tmp_path, caplog):
    first, second, at = ("<45", "female", 0), (">=70", "male", 1), ("<45", "male", 0)
    counts = {**PLANTED, first: 19, second: 10, at: 20}
    assert _run(monkeypatch, tmp_path, counts)[:2] == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        (
            "dataset uci is excluded: no label-1 cell passes the count filter; training cells "
            "below 20 records: <45/female/0 count=19, >=70/male/1 count=10"
        )
    ]


def test_an_excluded_dataset_with_no_short_cell_names_the_thinning(monkeypatch, tmp_path, caplog):
    """No label-1 cell of 49 or fewer keeps 5 records at a fraction of 0.900 or more."""
    counts = {key: 49 if key[2] else 101 for key in GRID}
    assert _run(monkeypatch, tmp_path, counts)[:2] == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        (
            "dataset uci is excluded: no label-1 cell passes the count filter; "
            "none can be thinned to 5 to 19 records"
        )
    ]


@pytest.mark.parametrize(
    ("count", "fraction", "kept"),
    [
        *((420, 0.953, 19), (50, 0.9, 5), (190, 0.9, 19), (200, 0.901, 19), (3674, 0.995, 18)),
        (19_000, 0.999, 19),
    ],
)
def test_the_thin_fraction_is_the_smallest_leaving_at_most_19(count, fraction, kept):
    assert thin_fraction(count) == (fraction, kept)


@pytest.mark.parametrize("count", [0, 19, 49, 100_000])
def test_a_count_no_fraction_brings_to_5_to_19_has_none(count):
    assert thin_fraction(count) is None


def test_a_larger_cell_that_fails_the_filter_is_passed_over():
    chosen = removed_cell({**PLANTED, ("<45", "female", 1): 100_000})
    assert chosen is not None
    assert (chosen.cell, chosen.training_count, chosen.fraction) == (LARGEST, 420, 0.953)


def test_an_unknown_dataset_is_a_usage_error():
    with pytest.raises(SystemExit) as stopped:
        main(["cell", "nowhere"])
    assert stopped.value.code == 2
