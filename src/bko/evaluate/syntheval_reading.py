"""`python -m bko.evaluate syntheval RUN --folder FOLDER --rows PATH`: SynthEval's metrics per fill.

`run_syntheval` binds the `rows` store at PATH to FOLDER, and for each replica fill
(`bko.evaluate.syntheval_inputs.fills`) writes the fill's inputs into a temporary directory, logs
each file's sha256, runs `score.py` under the `.venv` of `--bench-dir` (default: this checkout's
`bench/syntheval/`) through an injectable runner, seeded with the fill's holdout seed, and reads
back the metrics it writes. It returns one CSV row per holdout, arm
and metric, and makes no API call. ADR `research/syntheval-reading` records the reading; ADR
`tooling/benchmark-tools-outside-the-lock` the environment, which `make syntheval-env` builds.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import logging
import math
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

from bko.datasets.errors import UnavailableError
from bko.evaluate import bench_runner
from bko.evaluate.bench_runner import Runner, scored
from bko.evaluate.context import Context
from bko.evaluate.data import load
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.provenance import log_versions
from bko.evaluate.rows_read import bind, read_rows
from bko.evaluate.run_folder import read_folder
from bko.evaluate.scoring import data_dir
from bko.evaluate.shared import logged_params
from bko.evaluate.syntheval_inputs import OUT, SynthevalFill, export, fills, score_argv


logger = logging.getLogger("bko.evaluate")

COLUMNS: Final = ("holdout", "arm", "metric", "value")
"""The CSV's columns: one row per holdout, replica fill and metric."""

TOOL: Final = "SynthEval"
"""The benchmark's name, as the runner's messages give it."""


def bench_dir() -> Path:
    """`bench/syntheval/` at the root of the checkout this package runs from.

    Raises:
        UnavailableError: As `default_data_dir`, outside a checkout.
    """
    return bench_runner.bench_dir("syntheval")


def run_script(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """`bench_runner.run_script` under `TOOL`'s name and its default timeout.

    Raises:
        ScriptTimeoutError: As `bench_runner.run_script`.
    """
    return bench_runner.run_script(argv, tool=TOOL)


def run_syntheval(
    args: argparse.Namespace, context: Context, *, runner: Runner = run_script
) -> str:
    """The `syntheval` command over `context`, the context of the run `args.run`; the CSV.

    It logs the versions, `syntheval store=%s sha256=%s`, per fill
    `syntheval start holdout=%d arm=%s`, then, under `Experiment.partial_replica`, for a replica
    that filled partially `replica-short holdout=%d arm=%s rows=%d` from its `arm` line's `short`
    params, as `compare` logs it, per input file
    `syntheval input holdout=%d arm=%s file=%s sha256=%s`, then
    `syntheval holdout=%d arm=%s rows=%d metrics=%d`, and last `syntheval rows=%d sha256=%s`,
    the CSV's rows and sha256. The script runs from `args.bench_dir`, else `bench_dir()`.

    Raises:
        UnavailableError: If the bench directory's `.venv` holds no interpreter, naming
            `make syntheval-env`, before any file is read.
        IdentityError: As `bind`, `fills` and `_log_short`.
        EvaluationError: As `bench_runner.scored`: if the script runs past its timeout or exits
            non-zero, with the last `TAIL` lines of its stdout and its stderr, or writes no JSON
            object of metric name to number or null.
    """
    bench = bench_dir() if args.bench_dir is None else args.bench_dir
    python, script = bench / ".venv" / "bin" / "python", bench / "score.py"
    if not python.is_file():
        msg = f"no SynthEval environment at {python}; run make syntheval-env"
        raise UnavailableError(msg)
    log_versions()
    folder, rows = read_folder(args.folder), read_rows(args.rows)
    logger.info("syntheval store=%s sha256=%s", args.rows, rows.sha256)
    data = load(context.dataset, data_dir(args), context)
    frame = data.frame
    bind(rows, folder, frame, run=args.run, data=data.digest)
    argv = functools.partial(
        score_argv,
        python=python,
        script=script,
        target=frame.label,
        categorical=[*frame.categorical, frame.label],
    )
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    written = 0
    for fill in fills(folder, rows, data, context.experiment):
        logger.info("syntheval start holdout=%d arm=%s", fill.holdout, fill.arm)
        if context.experiment.partial_replica:
            _log_short(fill, folder.arms[fill.holdout, fill.arm])
        metrics = _scored(fill, runner, argv)
        for metric, value in metrics.items():
            writer.writerow((fill.holdout, fill.arm, metric, "" if value is None else repr(value)))
            written += 1
        logger.info(
            "syntheval holdout=%d arm=%s rows=%d metrics=%d",
            fill.holdout,
            fill.arm,
            len(fill.synthetic),
            len(metrics),
        )
    text = out.getvalue()
    logger.info("syntheval rows=%d sha256=%s", written, hashlib.sha256(text.encode()).hexdigest())
    return text


def _log_short(fill: SynthevalFill, line: str) -> None:
    """Log `replica-short holdout=%d arm=%s rows=%d` when the fill's `arm` line names a `short`.

    The line is `compare`'s, the rows the sum of the `short` params; the fill is scored as any.

    Raises:
        IdentityError: As `bko.evaluate.shared.logged_params`.
    """
    short = logged_params(line).get("short")
    if isinstance(short, Mapping) and short:
        missing = sum(cast("Mapping[str, int]", short).values())
        logger.info("replica-short holdout=%d arm=%s rows=%d", fill.holdout, fill.arm, missing)


def _scored(
    fill: SynthevalFill, runner: Runner, argv: Callable[..., list[str]]
) -> dict[str, float | None]:
    """`fill`'s metrics: its inputs exported to a temporary directory, the script run on them.

    `argv` is `score_argv` with every keyword but `inputs` and `seed` bound; the seed is the
    fill's holdout seed. Each input file logs its `syntheval input` line.

    Raises:
        EvaluationError: As `bench_runner.scored`, a value other than a number or null refused;
            a non-finite number reads as None.
    """
    with tempfile.TemporaryDirectory(prefix="syntheval-") as name:
        inputs = Path(name)
        for file, sha in export(fill, inputs).items():
            logger.info(
                "syntheval input holdout=%d arm=%s file=%s sha256=%s",
                fill.holdout,
                fill.arm,
                file,
                sha,
            )
        found = scored(
            runner,
            argv(inputs=inputs, seed=fill.holdout),
            inputs / OUT,
            tool=TOOL,
            where=f"{fill.arm}/{fill.holdout}",
            valid=_value,
        )
    numbers = cast("dict[str, float | None]", found)
    return {
        name: None if value is None or not math.isfinite(value) else float(value)
        for name, value in numbers.items()
    }


def _value(value: object) -> bool:
    """Whether `value` is a number or null (a JSON `true` is not a number)."""
    return value is None or (isinstance(value, int | float) and not isinstance(value, bool))


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `syntheval` subcommand to `commands`."""
    reading = commands.add_parser(
        "syntheval", help="score each replica fill of a run's store under SynthEval's metrics"
    )
    reading.add_argument("run", nargs="?", default=DEFAULT_RUN, help="the named run; default: e1")
    reading.add_argument("--folder", type=Path, required=True, help="the run's folder under runs/")
    reading.add_argument(
        "--rows", type=Path, required=True, help="the folder's store, which `rows` wrote"
    )
    reading.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
    reading.add_argument(
        "--bench-dir",
        type=Path,
        default=None,
        help="the directory of score.py and its .venv; default: this checkout's bench/syntheval",
    )
