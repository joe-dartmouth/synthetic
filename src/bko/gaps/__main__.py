"""Command line for gap detection: `python -m bko.gaps <command>`.

The commands are `uci`, `synthea`, `first-flag`, and one per catalogued dataset
(`bko.ontology.catalog`), named as its entry.

`uci` fetches UCI Heart Disease and the releases its field mappings name into the data root if
they are absent, splits the records, and lists the training split's gaps under each definition of
`bko.gaps.definitions`, as (cell, statement) pairs, then the cells holding fewer training records
than the threshold. `synthea` generates the population E2 reads if it is absent, fetches the
releases its code mappings name, and for each of E2's ablations lists every definition's gaps and
the count-based ones before and after the removal, marking the gaps the removed patients account
for. `first-flag` reads the same population and, for each of E2's whole ablations, lists where each
detector first flags each truth item as the cases go one at a time (`bko.gaps.scan`). A catalogued
dataset's command fetches its sources and the releases its rows name, splits its records at
`SPLIT_SEED` and lists the training split's gaps as `uci` does (`bko.gaps.listing`), after
logging its records' `data` line and its `split` line. Each writes one CSV to stdout, the same
bytes on every run over the same inputs, and nothing unless the whole report is built; each
input's identity, each cell's records, each flagged concept, each list's length, each detector's
recovery and the report's digest go to stderr through logging, and `synthea` and `uci` also log
D1's sweep there (`bko.gaps.sweep`): a `sweep` line per setting and, for `synthea`, a `chosen`
line naming the level its rule picks.
Every command first logs the `versions` line (`bko.core.versions.log_versions`): the commit,
whether its tree is dirty, and the libraries' versions.
`docs/DEVELOPMENT.md` (Gap detection) is the usage home.

Exit codes: 0 the report is written; 1 an unexpected error, with its traceback; 2 the command could
not run; 3 the data or a release contradicts its pin or schema.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import logging
import sys
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, TextIO

from bko.bkb.errors import BKBError
from bko.bkb.structure import BKB
from bko.core.logs import configure
from bko.core.versions import log_versions
from bko.datasets.ablation import AblationSpec
from bko.datasets.cells import CELL_COLUMNS
from bko.datasets.errors import DatasetError
from bko.datasets.fetch import UrlOpener, default_data_dir, open_https
from bko.datasets.frames import digest, log_data
from bko.datasets.sources import SYNTHEA_JAR, UCI_HEART_DISEASE, Source
from bko.datasets.split import SPLIT_SEED, log_split, split
from bko.datasets.synthea import Population, load_population
from bko.datasets.synthea_run import Runner, SyntheaRun, default_java, ensure_population, run_java
from bko.datasets.uci import UCI_FRAME
from bko.gaps.definitions import Definition
from bko.gaps.experiment import E2_ABLATIONS, E2_RUN, SYNTHEA, AblationRun, run_ablation, share
from bko.gaps.listing import listed, log_cells, log_observed
from bko.gaps.observe import observe_population, record_cells
from bko.gaps.report import STATEMENT_COLUMNS, Label, Row, cell_cells, labeller, statement_cells
from bko.gaps.scan import FIRST_FLAG_COLUMNS, first_flag_rows, log_first_flags, scan
from bko.gaps.scope import load_scope, load_uci_scope
from bko.gaps.sweep import Sweep, choose, log_choice, log_sweep, sweep
from bko.ontology.catalog import CATALOG, Catalogued
from bko.ontology.mapping import CODE_MAPPINGS, FIELD_MAPPINGS, RELEASES
from bko.ontology.schema import CodeMapping, FieldMapping
from bko.ontology.terms import Ontology


logger = logging.getLogger("bko.gaps")

FIXED_COMMANDS: Final = ("uci", "synthea", "first-flag")
"""The commands that are not a catalogued dataset's; no catalog entry may take one's name."""
CLOSED_DETECTORS: Final = frozenset({Definition.SUBGROUP.value, "count"})
"""The detectors that, under a removal of whole patients, put no gap new outside the truth and
lose none (`bko.gaps.experiment`); a reading of either that does is a defect."""
SYNTHEA_COLUMNS: Final[Row] = (
    "ablation",
    "detector",
    *STATEMENT_COLUMNS,
    *CELL_COLUMNS,
    "before",
    "after",
    "truth",
)


@dataclass(frozen=True, slots=True)
class Context:
    """What the commands reach outside the process; tests replace each field.

    Attributes:
        open_url: The HTTPS opener.
        uci: The pinned UCI archive.
        releases: The pinned release for each concept prefix.
        field_rows: The UCI field mappings.
        code_rows: The Synthea code mappings.
        synthea_jar: The pinned Synthea jar.
        resolve_java: Returns the Java to run Synthea with and its version line.
        runner: Runs Synthea's argv in a directory and returns its exit status.
        run: The Synthea population E2 reads.
        ablations: E2's ablations by name, in report order.
        catalog: The catalogued datasets by name, each listed by its own command.
    """

    open_url: UrlOpener = open_https
    uci: Source = UCI_HEART_DISEASE
    releases: Mapping[str, Source] = RELEASES
    field_rows: tuple[FieldMapping, ...] = FIELD_MAPPINGS
    code_rows: tuple[CodeMapping, ...] = CODE_MAPPINGS
    synthea_jar: Source = SYNTHEA_JAR
    resolve_java: Callable[[], tuple[Path, str]] = default_java
    runner: Runner = run_java
    run: SyntheaRun = E2_RUN
    ablations: Mapping[str, AblationSpec] = E2_ABLATIONS
    catalog: Mapping[str, Catalogued] = CATALOG


def main(
    argv: Sequence[str] | None = None,
    *,
    context: Context | None = None,
    out: TextIO | None = None,
) -> int:
    """Run one subcommand and return its exit code.

    Args:
        argv: The arguments after the program name; `sys.argv[1:]` when omitted.
        context: The outside world; the real one when omitted.
        out: Where the report goes; stdout when omitted.

    Returns:
        0 done, 2 the command could not run, a BKB error included, 3 the data contradicts its pin
            or schema or a BKB document is malformed. Any other exception propagates, so the
            process exits 1.

    Raises:
        ValueError: If a catalog entry takes the name of one of `FIXED_COMMANDS`.
    """
    context = Context() if context is None else context
    args = _parser(context.catalog).parse_args(argv)
    log_versions()
    try:
        data_dir = args.data_dir.resolve() if args.data_dir is not None else default_data_dir()
        fixed = dict(zip(FIXED_COMMANDS, (_uci, _synthea, _first_flag), strict=True))
        command = fixed.get(args.command, partial(_catalogued, name=args.command))
        logger.info(
            "data_dir=%s pandas=%s scipy=%s",
            data_dir,
            importlib.metadata.version("pandas"),
            importlib.metadata.version("scipy"),
        )
        rows = command(data_dir, context)
    except (DatasetError, BKBError) as exc:
        # The message is the diagnosis; a traceback would read as a crash in the loader.
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return exc.exit_code
    except OSError as exc:
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return 2
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    text = buffer.getvalue()
    digest = hashlib.sha256(text.encode()).hexdigest()
    logger.info("gaps rows=%d sha256=%s", len(rows) - 1, digest)
    (out or sys.stdout).write(text)
    return 0


def configure_logging() -> None:
    """Send INFO and higher, and every warning, to stderr, keeping stdout for the report."""
    configure()


def _parser(catalog: Mapping[str, Catalogued]) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="the data root; default: data/ at the repository root",
    )
    parser = argparse.ArgumentParser(prog="python -m bko.gaps", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "uci",
        parents=[common],
        help="list each definition's gaps and the count-based ones in the UCI training split",
    )
    commands.add_parser(
        "synthea",
        parents=[common],
        help=(
            "list each definition's gaps and the count-based ones before and after "
            "each of E2's ablations"
        ),
    )
    commands.add_parser(
        "first-flag",
        parents=[common],
        help="find where each detector first flags a truth item as E2's whole ablations thin",
    )
    for name in catalog:
        if name in FIXED_COMMANDS:
            msg = f"catalog entry {name} takes the name of the fixed gaps command {name}"
            raise ValueError(msg)
        commands.add_parser(
            name,
            parents=[common],
            help=f"list each definition's gaps and the count-based ones in {name}'s training split",
        )
    return parser


def _uci(data_dir: Path, context: Context) -> list[Row]:
    scope = load_uci_scope(
        data_dir,
        uci=context.uci,
        releases=context.releases,
        field_rows=context.field_rows,
        open_url=context.open_url,
    )
    return listed(
        scope.parts.train,
        axes=UCI_FRAME.cell_axes,
        ontologies=scope.ontologies,
        fragments=scope.fragments,
        cells=scope.cells,
    )


def _catalogued(data_dir: Path, context: Context, *, name: str) -> list[Row]:
    """List the gaps of catalogued dataset `name`'s training split at `SPLIT_SEED`.

    Logs one `data` line for the loaded records (`bko.datasets.frames.log_data`) and one `split`
    line (`bko.datasets.split.log_split`) before the listing's own lines.
    """
    entry = context.catalog[name]
    records, spec = entry.read(data_dir, open_url=context.open_url)
    log_data(
        logger,
        dataset=entry.name,
        frame=spec,
        records=len(records),
        records_digest=digest(records),
        agreement=entry.agreement,
    )
    parts = split(records, seed=SPLIT_SEED, axes=spec.cell_axes)
    log_split(parts)
    train = parts.train
    releases = entry.resolved_releases(context.releases)
    ontologies, fragments = load_scope(
        {row.concept for row in entry.rows}, data_dir, releases=releases, open_url=context.open_url
    )
    cells = record_cells(train, entry.rows, name=entry.name, axes=spec.cell_axes)
    return listed(
        train, axes=spec.cell_axes, ontologies=ontologies, fragments=fragments, cells=cells
    )


def _population(
    data_dir: Path, context: Context
) -> tuple[Population, dict[str, Ontology], tuple[BKB, ...]]:
    directory = ensure_population(
        context.run,
        data_dir,
        jar_source=context.synthea_jar,
        open_url=context.open_url,
        resolve_java=context.resolve_java,
        runner=context.runner,
    )
    population = load_population(directory, snapshot_date=context.run.snapshot_date)
    concepts = {row.concept for row in context.code_rows}
    ontologies, fragments = _ontology(concepts, data_dir, context)
    log_observed(observe_population(population, context.code_rows, name=SYNTHEA))
    return population, ontologies, fragments


def _first_flag(data_dir: Path, context: Context) -> list[Row]:
    population, ontologies, fragments = _population(data_dir, context)
    label = labeller(ontologies)
    rows: list[Row] = [FIRST_FLAG_COLUMNS]
    for name, spec in context.ablations.items():
        if spec.fraction != 1:
            logger.info("first-flag skip ablation=%s fraction=%s", name, spec.fraction)
            continue
        flags = scan(name, population, spec, fragments, context.code_rows)
        log_first_flags(name, flags)
        rows.extend(first_flag_rows(name, flags, label))
    return rows


def _synthea(data_dir: Path, context: Context) -> list[Row]:
    population, ontologies, fragments = _population(data_dir, context)
    label = labeller(ontologies)
    rows: list[Row] = [SYNTHEA_COLUMNS]
    swept: list[Sweep] = []
    for name, spec in context.ablations.items():
        run = run_ablation(name, population, spec, fragments, context.code_rows)
        logger.info(
            "ablation name=%s codes=%s age_band=%s sex=%s edges=%s fraction=%s seed=%d removed=%d",
            name,
            ",".join(sorted(spec.codes)),
            spec.age_band,
            spec.sex,
            ",".join(str(edge) for edge in spec.edges),
            spec.fraction,
            spec.seed,
            len(run.ablation.removed),
        )
        log_cells(run.before_cells, f"ablation={name} when=before")
        log_cells(run.after_cells, f"ablation={name} when=after")
        for definition in Definition:
            logger.info(
                "bko ablation=%s definition=%s before=%d after=%d listed=%d",
                name,
                definition,
                len(run.before[definition]),
                len(run.after[definition]),
                len(run.listed(definition)),
            )
        readings = [(definition.value, run.reading(definition)) for definition in Definition]
        for detector, reading in [*readings, ("count", run.count)]:
            logger.info(
                "recovery ablation=%s detector=%s truth=%d eligible=%d recovered=%d outside=%d "
                "new_outside=%d vanished=%d",
                name,
                detector,
                reading.truth,
                reading.eligible,
                reading.recovered,
                reading.outside,
                reading.new_outside,
                reading.vanished,
            )
            if detector in CLOSED_DETECTORS and (reading.new_outside or reading.vanished):
                logger.warning(
                    "invariant ablation=%s detector=%s: a removal of whole patients puts no gap "
                    "new outside the truth and loses none, so this reading is a defect",
                    name,
                    detector,
                )
        detections = [(definition.value, run.detection(definition)) for definition in Definition]
        for detector, found in [*detections, ("count", run.count_detection)]:
            logger.info(
                "detection ablation=%s detector=%s sensitivity=%s specificity=%s",
                name,
                detector,
                share(found.sensitivity),
                share(found.specificity),
            )
        swept.append(sweep(run, fragments))
        log_sweep(swept[-1])
        rows.extend(_ablation_rows(run, label))
    log_choice(choose(swept))
    return rows


def _ablation_rows(run: AblationRun, label: Label) -> Iterator[Row]:
    truth = set(run.truth)
    for definition in Definition:
        before, after = set(run.before[definition]), set(run.after[definition])
        for gap in run.listed(definition):
            flags = _flags(gap, before, after, truth)
            yield (
                run.name,
                definition.value,
                *statement_cells(gap.statement, label),
                *cell_cells(gap.cell),
                *flags,
            )
    flagged_before = {gap.cell for gap in run.count_before}
    flagged_after = {gap.cell for gap in run.count_after}
    fell = set(run.count_truth)
    listed = flagged_before | flagged_after | fell
    grid = run.ablation.before[list(CELL_COLUMNS)].itertuples(index=False, name=None)
    for band, sex, target in grid:
        cell = (str(band), str(sex), int(target))
        if cell in listed:
            flags = _flags(cell, flagged_before, flagged_after, fell)
            yield (run.name, "count", "", "", "", "", "", cell[0], cell[1], str(cell[2]), *flags)


def _flags(
    item: object, before: Collection[object], after: Collection[object], truth: Collection[object]
) -> Row:
    return (str(item in before), str(item in after), str(item in truth))


def _ontology(
    concepts: Collection[str], data_dir: Path, context: Context
) -> tuple[dict[str, Ontology], tuple[BKB, ...]]:
    return load_scope(concepts, data_dir, releases=context.releases, open_url=context.open_url)


if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
