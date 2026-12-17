"""The privacy command's inputs: a run over `DISTINCT`, its store and its `privacy` reading.

`context` scores on `DISTINCT` and fails any API call, `stored` scores a folder and stores its
fills, `privacy` reads stores, and `split` draws training and test records around `CELL`.
"""

from __future__ import annotations

import dataclasses
import io
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from bko.baselines.methods import Runner
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.experiment import REAL_ARM, Experiment
from tests._datasets_fixtures import archive, cleveland_line, pin
from tests._gaps_fixtures import ladder_releases
from tests._generate_fixtures import SIZES
from tests._ontology_fixtures import RoutingOpener
from tests.test_evaluate_privacy import random_records
from tests.test_evaluate_rows import BASELINE_ARMS, REAL
from tests.test_evaluate_shared import FORMAT, rescorer


CELL = ("<55", "female", 1)
"""The removed cell of `PRIVATE` and of the planted removal."""

PRIVATE = dataclasses.replace(REAL, arms=("none", REAL_ARM, "smote"), comparators=("none", "smote"))
"""`REAL` with a row-adding baseline beside `real`, and `none`, which adds no rows."""


def placed(records: pd.DataFrame, *, inside: bool) -> pd.DataFrame:
    """`records` moved into `CELL`, or out of it into men."""
    if inside:
        return records.assign(age=45, sex=0, target=1)
    return records.assign(sex=1)


def split(seed: int, *, test_outside: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test records: men outside `CELL`, a few women in it on each side."""
    train = pd.concat(
        [
            placed(random_records(UCI_FRAME, 200, seed=seed), inside=False),
            placed(random_records(UCI_FRAME, 5, seed=seed + 1), inside=True),
        ],
        ignore_index=True,
    )
    test = pd.concat(
        [
            placed(random_records(UCI_FRAME, test_outside, seed=seed + 2), inside=False),
            placed(random_records(UCI_FRAME, 5, seed=seed + 3), inside=True),
        ],
        ignore_index=True,
    )
    return train, test


def _distinct() -> bytes:
    """`UCI_E1`'s cells, each record's blood pressure, cholesterol, heart rate and ST depression
    drawn at random."""
    rng = np.random.default_rng(0)
    lines = [
        cleveland_line(
            age=age,
            sex=sex,
            num=num,
            cp="4.0" if (age, sex) == (40, 0) else "1.0",
            trestbps=f"{rng.integers(100, 180)}.0",
            chol=f"{rng.integers(150, 350)}.0",
            thalach=f"{rng.integers(100, 190)}.0",
            oldpeak=f"{rng.integers(0, 40) / 10}",
        )
        for (age, sex, num), size in {**SIZES, (40, 0, 1): 5}.items()
        for _ in range(size)
    ]
    return archive("\n".join(lines) + "\n")


DISTINCT = _distinct()
DISTINCT_PIN = pin(DISTINCT)


def _no_send() -> object:
    msg = "the privacy reading made an API call"
    raise AssertionError(msg)


def context(
    tmp_path: Path,
    *,
    experiment: Experiment = PRIVATE,
    runs: dict | None = None,
    runs_dir: Path | None = None,
    arms: Mapping[str, Runner] = BASELINE_ARMS,
) -> Context:
    """A context over `DISTINCT` with `experiment` and `arms`, whose any call fails, its runs
    root `runs_dir` or else `tmp_path`."""
    ctx = rescorer(experiment=experiment, arms=arms)
    _, served = ladder_releases()
    opener = RoutingOpener({**served, DISTINCT_PIN.url: DISTINCT})
    root = tmp_path if runs_dir is None else runs_dir
    ctx = dataclasses.replace(ctx, open_url=opener, uci=DISTINCT_PIN, send=_no_send, runs_dir=root)
    return ctx if runs is None else dataclasses.replace(ctx, runs=runs)


def stored(
    tmp_path: Path,
    caplog,
    *,
    name: str = "run",
    experiment: Experiment = PRIVATE,
    root: Path | None = None,
    arms: Mapping[str, Runner] = BASELINE_ARMS,
) -> tuple[Path, Path]:
    """`experiment`'s folder `name` under `root`, default `tmp_path`, scored on `DISTINCT` by
    `arms`, and its store, in `tmp_path`."""
    ctx = context(tmp_path, experiment=experiment, arms=arms)
    folder = (tmp_path if root is None else root) / name
    folder.mkdir(parents=True)
    out = io.StringIO()
    caplog.set_level(logging.INFO)
    caplog.clear()
    assert main(["score", "--data-dir", str(tmp_path / "data")], context=ctx, out=out) == 0
    (folder / "scores.csv").write_text(out.getvalue(), encoding="utf-8")
    lines = "".join(FORMAT.format(record) + "\n" for record in caplog.records)
    (folder / "scores.log").write_text(lines, encoding="utf-8")
    store = tmp_path / f"{name}.jsonl"
    argv = ["rows", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data")]
    assert main(argv, context=ctx, out=io.StringIO()) == 0
    caplog.clear()
    return folder, store


def privacy(
    tmp_path: Path,
    *stores: Path,
    run: str = "e1",
    runs: dict | None = None,
    runs_dir: Path | None = None,
    flags: tuple[str, ...] = (),
    experiment: Experiment = PRIVATE,
) -> tuple[int, str]:
    argv = ["privacy", run, "--data-dir", str(tmp_path / "data"), *flags]
    for store in stores:
        argv += ["--rows", str(store)]
    out = io.StringIO()
    ctx = context(tmp_path, experiment=experiment, runs=runs, runs_dir=runs_dir)
    code = main(argv, context=ctx, out=out)
    return code, out.getvalue()
