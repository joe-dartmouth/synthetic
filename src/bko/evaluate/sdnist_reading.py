"""`python -m bko.evaluate sdnist RUN --folder F --rows PATH --holdout H`: SDNist on one replica.

`run_sdnist` binds the `rows` store at PATH to F, takes holdout H's `bko-direct` replica fill
(`bko.evaluate.syntheval_inputs.fills`), writes it back in its excerpt's coding
(`bko.datasets.crc.excerpt_text`) and extracts the verified bundle as SDNist's data root
(`bko.datasets.crc.extracted`), both into a temporary directory, then runs `score.py` under the
`.venv` of `bench_dir()` through an injectable runner against the excerpt's SDNist target. It
returns one CSV row per metric and makes no API call. ADR `research/crc-acs-comparison` records
the reading; ADR `tooling/benchmark-tools-outside-the-lock` the environment, which
`make sdnist-env` builds.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import logging
import math
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Final

from bko.datasets.crc import EXCERPTS, derived_lookup, excerpt_records, excerpt_text, extracted
from bko.datasets.errors import UnavailableError
from bko.datasets.fetch import default_data_dir, read_verified
from bko.datasets.frames import FrameSpec
from bko.datasets.synthea_run import child_environment
from bko.evaluate.context import Context
from bko.evaluate.data import load
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import DIRECT_ARM
from bko.evaluate.provenance import log_versions
from bko.evaluate.rows_read import bind, read_rows
from bko.evaluate.run_folder import Folder, read_folder
from bko.evaluate.scoring import data_dir
from bko.evaluate.syntheval_inputs import REPLICA, SynthevalFill, fills
from bko.evaluate.syntheval_reading import TAIL, THREADS, TIMEOUT_SECONDS, Runner


logger = logging.getLogger("bko.evaluate")

COLUMNS: Final = ("holdout", "arm", "metric", "value")
"""The CSV's columns: one row per metric of the one fill scored."""

ARM: Final = f"{DIRECT_ARM}{REPLICA}"
"""The fill the reading scores: `bko-direct`'s replica."""

DATA: Final = "deid.csv"
"""The written fill, beside the data root and the script's output in the temporary directory."""

OUT: Final = "out.json"
"""The file the script writes its metrics to."""


def bench_dir() -> Path:
    """`bench/sdnist/` at the root of the checkout this package runs from.

    Raises:
        UnavailableError: As `default_data_dir`, outside a checkout.
    """
    return default_data_dir().parent / "bench" / "sdnist"


def run_script(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run `argv` with no stdin, its stdout and stderr captured as text.

    The script gets `PATH`, `HOME`, the locale variables and `THREADS` only, so no credential
    reaches it.

    Raises:
        EvaluationError: If it runs longer than `TIMEOUT_SECONDS`.
    """
    try:
        return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            env=child_environment() | THREADS,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"the SDNist script ran longer than {TIMEOUT_SECONDS:g} s"
        raise EvaluationError(msg) from exc


def score_argv(
    *, python: Path, script: Path, data: Path, target: str, root: Path, out: Path
) -> list[str]:
    """The call of `script` under `python` on the written fill `data` against `target`."""
    return [
        str(python),
        str(script),
        "--data",
        str(data),
        "--target",
        target,
        "--data-root",
        str(root),
        "--out",
        str(out),
    ]


def environment_versions(venv: Path) -> tuple[str, str]:
    """The Python version `venv`'s `pyvenv.cfg` states and the SDNist version installed in it.

    Either is `unknown` when the environment does not state it.
    """
    python = "unknown"
    config = venv / "pyvenv.cfg"
    if config.is_file():
        for line in config.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "version_info":
                python = value.strip()
    infos = sorted(venv.glob("lib/python*/site-packages/sdnist-*.dist-info"))
    version = "unknown"
    if len(infos) == 1:
        version = infos[0].name.removeprefix("sdnist-").removesuffix(".dist-info")
    return python, version


def run_sdnist(args: argparse.Namespace, context: Context, *, runner: Runner = run_script) -> str:
    """The `sdnist` command over `context`, the context of the run `args.run`; the CSV.

    It logs the versions, `sdnist python=%s version=%s` (the environment's), then
    `sdnist store=%s sha256=%s`, `sdnist start holdout=%d arm=%s`,
    `sdnist file holdout=%d arm=%s rows=%d sha256=%s` for the written fill,
    `sdnist holdout=%d arm=%s metrics=%d`, and last `sdnist rows=%d sha256=%s`, the CSV's rows
    and sha256.

    Raises:
        UnavailableError: If `bench_dir()`'s `.venv` holds no interpreter, naming
            `make sdnist-env`, before any file is read.
        EvaluationError: If the run's dataset is no CRC excerpt; as `run_script`; or if the
            script exits non-zero, with the last lines of its stdout and stderr, or writes no
            JSON object of metric name to finite number.
        IdentityError: As `bind` and `fills`, or if the folder holds no `bko-direct` replica fill
            of `args.holdout`.
        DatasetError: As `load`, `read_verified` and the excerpt's reading.
    """
    bench = bench_dir()
    venv = bench / ".venv"
    python, script = venv / "bin" / "python", bench / "score.py"
    if not python.is_file():
        msg = f"no SDNist environment at {python}; run make sdnist-env"
        raise UnavailableError(msg)
    name = context.dataset.value
    if name not in EXCERPTS:
        msg = f"sdnist reads a CRC excerpt's run; {args.run} reads {name}"
        raise EvaluationError(msg)
    log_versions()
    logger.info("sdnist python=%s version=%s", *environment_versions(venv))
    folder, rows = read_folder(args.folder), read_rows(args.rows)
    logger.info("sdnist store=%s sha256=%s", args.rows, rows.sha256)
    root = data_dir(args)
    data = load(context.dataset, root, context)
    bind(rows, folder, data.frame, run=args.run, data=data.digest)
    fill = _replica(fills(folder, rows, data, context.experiment), args.holdout, folder)
    bundle = read_verified(context.catalog[name].sources[0], root)
    logger.info("sdnist start holdout=%d arm=%s", fill.holdout, fill.arm)
    argv = functools.partial(score_argv, python=python, script=script, target=EXCERPTS[name].target)
    metrics = _scored(fill, data.frame, bundle, name=name, argv=argv, runner=runner)
    logger.info("sdnist holdout=%d arm=%s metrics=%d", fill.holdout, fill.arm, len(metrics))
    text = _csv(fill, metrics)
    logger.info("sdnist rows=%d sha256=%s", len(metrics), hashlib.sha256(text.encode()).hexdigest())
    return text


def _csv(fill: SynthevalFill, metrics: dict[str, float]) -> str:
    """The CSV of `fill`'s `metrics`: `COLUMNS`, then one row per metric in the script's order."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(
        (fill.holdout, fill.arm, metric, repr(value)) for metric, value in metrics.items()
    )
    return out.getvalue()


def _scored(
    fill: SynthevalFill,
    frame: FrameSpec,
    bundle: bytes,
    *,
    name: str,
    argv: Callable[..., list[str]],
    runner: Runner,
) -> dict[str, float]:
    """`fill`'s metrics: written as excerpt `name` beside the bundle's data root, then scored.

    `argv` is `score_argv` with every keyword but `data`, `root` and `out` bound. The written
    file logs its `sdnist file` line.

    Raises:
        ContractError: As `excerpt_records` and `extracted`.
        EvaluationError: As `_metrics`.
    """
    lookup = derived_lookup(excerpt_records(bundle, name, EXCERPTS))
    with tempfile.TemporaryDirectory(prefix="sdnist-") as work:
        directory = Path(work)
        written = excerpt_text(fill.synthetic, frame, lookup=lookup).encode()
        (directory / DATA).write_bytes(written)
        logger.info(
            "sdnist file holdout=%d arm=%s rows=%d sha256=%s",
            fill.holdout,
            fill.arm,
            len(fill.synthetic),
            hashlib.sha256(written).hexdigest(),
        )
        root = extracted(bundle, directory / "root", EXCERPTS)
        done = runner(argv(data=directory / DATA, root=root, out=directory / OUT))
        return _metrics(done, directory / OUT, where=f"{fill.arm}/{fill.holdout}")


def _replica(found: Iterable[SynthevalFill], holdout: int, folder: Folder) -> SynthevalFill:
    """The `ARM` fill of `holdout` among `found`, `fills`' fills.

    Raises:
        IdentityError: If none is.
    """
    for fill in found:
        if fill.holdout == holdout and fill.arm == ARM:
            return fill
    msg = f"holdout {holdout} has no {ARM} fill in {folder.path}"
    raise IdentityError(msg)


def _metrics(done: subprocess.CompletedProcess[str], path: Path, *, where: str) -> dict[str, float]:
    """The metrics the script wrote to `path`, once it exited 0.

    Raises:
        EvaluationError: If it exited non-zero, with the last lines of its stdout and stderr, or
            `path` holds no JSON object of metric name to finite number.
    """
    if done.returncode != 0:
        msg = f"the SDNist script exited {done.returncode} on {where}"
        msg += f"\nstdout:\n{_tail(done.stdout)}\nstderr:\n{_tail(done.stderr)}"
        raise EvaluationError(msg)
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"the SDNist script wrote no readable metrics on {where}: {exc}"
        raise EvaluationError(msg) from exc
    if not isinstance(found, dict) or not all(_number(value) for value in found.values()):
        msg = f"the SDNist script's metrics on {where} are not names to numbers: {found!r}"
        raise EvaluationError(msg)
    return {str(metric): float(value) for metric, value in found.items()}


def _tail(text: str | None) -> str:
    """The last `TAIL` lines of `text`."""
    return "\n".join((text or "").splitlines()[-TAIL:])


def _number(value: object) -> bool:
    """Whether `value` is a finite number (a JSON `true` is not a number)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `sdnist` subcommand to `commands`."""
    reading = commands.add_parser(
        "sdnist", help="score one holdout's bko-direct replica fill of a P4 run under SDNist"
    )
    reading.add_argument("run", help="the named run: p4-ma, p4-tx or p4-national")
    reading.add_argument("--folder", type=Path, required=True, help="the run's folder under runs/")
    reading.add_argument(
        "--rows", type=Path, required=True, help="the folder's store, which `rows` wrote"
    )
    reading.add_argument("--holdout", type=int, required=True, help="the holdout seed to score")
    reading.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
