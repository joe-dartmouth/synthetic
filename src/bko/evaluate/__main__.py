"""The evaluation's command line: `python -m bko.evaluate` and its subcommands.

The subcommands are `score`, `compare`, `merge`, `shared`, `rows`, `panel`, `privacy`, `truth`,
`representativeness`, `likelihood`, `contradictions`, `cell`, `trace`, `attribution`,
`syntheval`, `sdnist`, `accuracy`, `paired`, `means`, `widening`, `launch`, `supervise` and `queue`.

`score` loads the named run's dataset (`bko.evaluate.data`; for UCI it fetches UCI Heart Disease
into the data root if it is absent), runs every arm of E1 on each of its holdouts and writes the
scores to stdout as CSV. `compare SCORES` reads that CSV and writes
every contrast of E1's criteria, with each criterion's verdict, to stdout as CSV; its logs carry
each BKO arm's counts per fill and each replica arm's mean replica utility and fidelity.
`--candidate` judges another arm, a dry run whose verdict is not E1's; `--beside SCORES` logs the
judged arm read beside another file's arm, with no verdict (`bko.evaluate.beside`). Logs go to
stderr, and so does anything a library prints through Python's `sys.stdout` while a command runs.
`launch RUN_ID [RUN]` starts a paid `score` detached under `supervise` (`bko.evaluate.launch`);
RUN defaults to the run id's entry; `--rehearse` starts its rehearsal instead, `--resume STOPPED`
resumes a stopped run into the new folder (`--ceiling USD` raises a ceiling or projection stop's
ceiling for that resume alone), `--in-flight N` and `--parallel-attempts N` are forwarded to
`score` only when given, and `--retries R` caps the supervisor's resumes. `supervise RUN_ID RUN`
is internal to `launch`, which starts it: it runs `score` into the claimed folder and resumes
API-caused stops (`bko.evaluate.supervise`), and exits with the last segment's code, 128 plus
the signal's number for a child a signal killed, or 2 when it or a resume cannot run.
`shared RUN --folder FOLDER [--with FOLDER]...` rescores the run in FOLDER from its own files,
less every record a `--with` folder's arms copy, to stdout (`bko.evaluate.shared`).
`rows RUN --folder FOLDER --rows PATH` rescores the run in FOLDER the same way, with no `--with`,
and stores every fill of each holdout its checks pass in PATH, which must not exist
(`bko.evaluate.rows`).
`panel RUN --folder FOLDER --rows PATH` rescores the run in FOLDER under the classifier panel,
with calibration, from the store at PATH that `rows` wrote, to stdout (`bko.evaluate.panel`); a
run whose family adds a classifier outside the lock (`bko.evaluate.panel.EXTRA`) requires
`--fits FILE`, refused for any other run, as `score`'s is.
`privacy RUN --rows PATH...` reads the membership attack, NNDR and DCR of RUN's stores, one per
slice, whose folders sit under the runs root, to stdout, and logs the reading rule
(`bko.evaluate.membership`).
`truth RUN --rows PATH...` reads each arm's gap fill rows in RUN's removed cell against the
records the removal took, from the same stores, to stdout (`bko.evaluate.truth`).
`representativeness RUN --rows PATH...` reads each arm's gap fill rows in each flagged cell
against the cell's fused shares, and the cell's share of the arm's training set beside `real`'s,
from the same stores, to stdout (`bko.evaluate.representativeness`).
`merge RUN SCORES...` joins the scores files of holdout slices into the bytes one run of RUN writes,
to stdout (`bko.evaluate.merge`); it refuses files that share a holdout, whose holdouts are not
RUN's, whose columns differ, whose holdouts hold different scores' keys, or whose sibling
`scores.log` is missing or names other data, versions or configuration.
`contradictions` counts each data contradiction in the cells of every dataset's training split
at holdout seed 0, to stdout as CSV, with no API call (`bko.evaluate.contradictions`);
`contradictions RUN --rows PATH...` counts them, and the Diabetes coherence rules' breaks, in each
fill of RUN's stores instead (`bko.evaluate.added_contradictions`).
`cell DATASET [--data-dir DIR]` prints the label-1 cell with the most training records among those
the count filter passes, at holdout seed 0, with its count, thin fraction, cutoff and the training
split's sha256, to stdout as CSV, with no fit, draw or score (`bko.evaluate.cell`).
`trace RUN --folder FOLDER --holdout H --arm ARM [--record N]` writes one JSON line per record of
ARM's fill of holdout H in FOLDER with the facts that determine it, to stdout, with no API call
(`bko.evaluate.trace`).
`attribution RUN --trace PATH... [--data-dir DIR]` counts what each fill's record fields in the
trace files can be attributed to, as CSV, with no API call, loading the run's records from DIR
only for a frame built from them (`bko.evaluate.attribution`).
`syntheval RUN --folder FOLDER --rows PATH [--bench-dir DIR]` scores each replica fill of the store
at PATH under SynthEval's metrics in DIR's `.venv`, by default this checkout's `bench/syntheval/`,
to stdout as CSV (`bko.evaluate.syntheval_reading`).
`accuracy RUN SCORES` derives each holdout's accuracy at the 0.5 cutoff per arm, source and
model from the scores of a run on a fixed test split, with the label mean over its held records
as the prevalence, to stdout as CSV, with no API call (`bko.evaluate.accuracy`).
`paired [RUN] SCORES --pair ARM:AGAINST... --measure M... --scope S [--source SOURCE]
[--confidence LEVEL] [--holm-with PAIRED_CSV]... [--holm-size N]` reads each pair's contrast in each
measure with `compare`'s corrected interval, a two-sided p and Holm's adjusted p over the invocation
and its `--holm-with` files, in a family of N when given, to stdout as CSV, with no API call
(`bko.evaluate.paired`); `paired [RUN] COUNTS --pair ARM:AGAINST... --kind K... [--total]
--ratio-from SCORES [--confidence LEVEL] [--holm-with PAIRED_CSV]... [--holm-size N]` reads a
`contradictions --rows` CSV's kinds the same way, at the held-out ratio of the run's scores file.
`means RUN SCORES --measure M... --scope S... [--source SOURCE]...` writes each arm's mean and
sample standard deviation of each source, measure and scope over its defined holdouts, counting
the blank ones, to stdout as CSV, with no verdict and no API call (`bko.evaluate.means`).
`widening RUN --against RUN --folder FOLDER... --against-folder FOLDER... [--data-dir DIR]`
scores each `bko-direct` fill of both runs whole, less its widened records and less as many
unwidened ones, to stdout as CSV in the scores format, with no verdict and no API call
(`bko.evaluate.widening`).
`queue run TAG RUN=ID... --cpus N --gpus N` runs each named free whole run's stages as jobs under
`runs/queue/TAG/`, resuming the tag when it exists, and exits 0 when every job is complete, else
2; `queue status TAG` prints the tag's jobs as CSV (`bko.evaluate.queue`).
`likelihood [RUN] --candidates FILE...` reads one run's candidates files, one per slice of a sliced
run, as one, and logs G7's gate (`bko.evaluate.likelihood`).
`score --in-flight N` keeps at most N BKO calls in flight at once (`bko.generate.flight`).
`score --parallel-attempts N` runs a free arm's attempts N at a time
(`bko.evaluate.parallel_attempts`).
`score --fills FILE` keeps each fill a kept arm draws in FILE as each holdout ends
(`bko.evaluate.fill_store`).
`score --fits FILE` writes one provenance line per comparator fit to FILE as each holdout ends
(`bko.evaluate.fit_log`); a run with a comparator arm outside the lock (`bko.baselines.bench`)
requires it and any other run refuses it, and such a run refuses battery power and, on macOS, is
held awake by `caffeinate` while it runs. `launch` passes it for such a run.
`docs/DEVELOPMENT.md` (Evaluation) is the usage home.

`score --log PATH --candidates FILE` spends money: the BKO arms call the Messages API, every call
goes to the call log at PATH, and every candidate they generate, with its outcome, goes to the
candidates file FILE (`bko.evaluate.holdout_candidates`) as each holdout's gap fills and then its
replica fills are drained, so a stopped run's FILE lacks the stopped holdout's undrained fills;
neither file may exist. `score --replay LOG`
answers every BKO call from the call log at LOG instead. `score --resume STOPPED --log NEW`
finishes a stopped run: it answers the stopped log's answered calls from it and sends the rest
live, all into NEW; a ceiling or projection stop resumes only with `--ceiling USD`, the ceiling
that resume alone runs under. `score --rehearse` answers every BKO call with canned records
(`bko.evaluate.rehearse`), so the stop rules and spend lines run for free. `score g2
--candidates FILE` is free: its direct arm draws from the fused BKB (`bko.evaluate.direct`), writes
FILE, and takes no `--log`.

Exit codes: 0 done; 1 an unexpected error, with its traceback; 2 the command could not run,
including an existing call log or candidates file, a `--fills` file that exists, whose directory
does not or that another flag names, a run with a comparator arm outside the lock and no `--fits`
or `--fits` for a run with none, a `--fits` file that exists, whose directory does not or that
another flag names, a `--fits` run on battery power or whose power cannot be read or that
`caffeinate` cannot hold awake, the same of `panel --fits` for a classifier outside the lock, a
comparator whose child times out, crashes or breaks its event
protocol (`ToolError`), a `rows` store path that exists or whose directory does not,
paid arms with no `--log` or `--candidates`, a direct arm with no `--candidates` or over field rows
that nest in a chain, `--log`, `--replay`, `--resume` or `--rehearse` with no paid arm to build,
`--ceiling` with no `--resume`, `--candidates` with no paid or direct arm, one path for both files,
more than one of `--replay`, `--resume` and `--rehearse`, a call with no response, a failed gap
query, a run whose spend reached the ceiling, projects to it or stalled, a `launch` on battery power
or into a folder that holds a run, a `privacy` run with no reference arm or removed cell, a `truth`
run with no removal, a `representativeness` run with no `real` arm or whose store's folder holds no
`scores.csv`, a `contradictions` run without `--rows`, a `syntheval` run with no `make
syntheval-env` environment or whose script fails or runs past its timeout, an `sdnist` run with no
`make sdnist-env` environment, over no CRC excerpt, or whose script fails or runs past its timeout,
a `trace` of a holdout, arm or record the folder does not hold or over a call log line it cannot
read, an `accuracy` run with no fixed test split, one that sets `decontaminate` or whose test split
is empty, `accuracy` scores whose holdouts or arms are not the run's or that hold no recall and
precision, a `paired` reading of a pair naming one arm twice, a repeated pair, measure or kind, a
measure with no scope or with `--ratio-from` or `--total`, a kind with a scope or source, with no
`--ratio-from` or with `--total` and one kind, a file whose holdouts are not the run's or that lacks
a series a pair reads, or a `--holm-with` file with no sibling log (its name with `.log`), whose
sibling log holds other than exactly one `paired run=` line or one closing `paired rows=` line, is
not UTF-8, closes on a sha256 other than its file's, or repeating a contrast of its run, a
`--holm-size` below the family's defined p values, a `cell` dataset no label-1 cell of which
passes the count filter, a `widening` run without `bko-direct`, two `widening` runs that differ
outside their arms, ceiling and criteria, whose models or frames differ or of which only one holds
`bko-tree`, a `widening` run that sets `decontaminate`, a `widening` folder given twice, or a
holdout whose `against` fill widens more records than its `run` fill or whose unwidened records
are fewer than a count to drop, and scores whose validity cannot be read;
3 the data, a method's output, a scores file, a replay or a stopped log that cannot be resumed
contradicts its contract, or a `shared`, `rows`, `panel`, `privacy`, `truth`,
`representativeness`, `syntheval`, `sdnist`, `trace` or `widening` run folder or store fails an
identity check, an `sdnist` holdout without a `bko-direct` replica fill, a `trace` or `widening`
re-draw, a `widening` `full` form whose scores are not its folder's, and a `representativeness`
or `widening` folder's `scores.csv` whose sha256 is not its `scores` line's included, or a
`contradictions --rows` store does, or an `accuracy` scores file holds a recall without its
precision, or the reverse, or a recall and precision no calls give, or a `paired` counts file
breaks the `contradictions --rows` CSV's format, or a `paired
--holm-with` file's columns are not the paired CSV's or it holds a non-blank `p` outside [0, 1].
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import logging
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, TextIO

from bko.baselines.synthesizers import QUIET_LOGGERS
from bko.core.logs import configure
from bko.datasets.run_folders import RUN_ID
from bko.evaluate import workers
from bko.evaluate.accuracy import run_accuracy
from bko.evaluate.arguments import parser
from bko.evaluate.attribution import run_attribution
from bko.evaluate.cell import run_cell
from bko.evaluate.compare import compare
from bko.evaluate.context import Context
from bko.evaluate.data import load
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PAID_ARMS
from bko.evaluate.holdout_candidates import HoldoutCandidates
from bko.evaluate.launch import launch
from bko.evaluate.likelihood import candidates_file, likelihood
from bko.evaluate.means import run_means
from bko.evaluate.merge import merge
from bko.evaluate.named_runs import NamedRun, sliced
from bko.evaluate.paired import run_paired
from bko.evaluate.provenance import log_experiment, log_versions
from bko.evaluate.queue import run_queue
from bko.evaluate.reader_commands import (
    _contradictions,
    _panel,
    _privacy,
    _representativeness,
    _rows,
    _shared,
    _truth,
    _widening,
)
from bko.evaluate.resumes import resumable
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_context import runs_root
from bko.evaluate.runtime import from_args, running
from bko.evaluate.scoring import data_dir, interrupted_by_termination, score
from bko.evaluate.sdnist_reading import run_sdnist
from bko.evaluate.supervise import supervise
from bko.evaluate.syntheval_reading import run_syntheval
from bko.evaluate.trace import run_trace
from bko.generate.api import HTTP_LOGGERS
from bko.generate.resume_guard import Ceiling


logger = logging.getLogger("bko.evaluate")


def main(
    argv: Sequence[str] | None = None,
    *,
    context: Context | None = None,
    out: TextIO | None = None,
) -> int:
    """Run one subcommand and return the exit code.

    Args:
        argv: The arguments after the program name; `sys.argv[1:]` when omitted.
        context: The outside world; the real one when omitted.
        out: Where the CSV goes; stdout when omitted. `score` writes nothing unless the run
            succeeds; `compare` writes its table before it reads validity, so a validity it
            cannot read still leaves the interval criteria's table. The sink is bound before the
            command runs, and anything a library prints through Python's `sys.stdout` while it
            runs goes to stderr, so the sink carries only the CSV; output written to file
            descriptor 1 below Python is not redirected. `--help` still prints to stdout, and
            `sys.stdout` is restored when the command returns or fails.

    Returns:
        0 done, 2 the command could not run, 3 an input contradicts its contract; `supervise`
        returns its last segment's exit code, 128 plus the signal's number for a child a signal
        killed, or 2 when it cannot run or a resume cannot; `queue run` returns 2 when any job
        ends other than complete, a stop among the causes. Any other exception propagates, so the
        process exits 1 with its traceback.
    """
    context = context or Context()
    args = parser(__doc__).parse_args(argv)
    sink = out or sys.stdout
    try:
        with (
            contextlib.redirect_stdout(sys.stderr),
            running(from_args(args)),
            interrupted_by_termination(),
        ):
            if args.command != "score":
                return _other(args, context, sink)
            text = score(args, named_run(args.run, context))
    except workers.FAMILIES as exc:
        # The message is the diagnosis; a traceback would read as a crash.
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return exc.exit_code
    except OSError as exc:
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return workers.OS_ERROR_EXIT
    sink.write(text)
    return 0


_NAMED: Final[Mapping[str, Callable[[argparse.Namespace, Context], str]]] = MappingProxyType(
    {
        "trace": run_trace,
        "attribution": run_attribution,
        "syntheval": run_syntheval,
        "sdnist": run_sdnist,
        "accuracy": run_accuracy,
        "means": run_means,
    }
)
"""The subcommands that read their named run's context alone, by name."""


_WHOLE: Final[Mapping[str, Callable[[argparse.Namespace, Context], str]]] = MappingProxyType(
    {
        "shared": _shared,
        "rows": _rows,
        "panel": _panel,
        "privacy": _privacy,
        "truth": _truth,
        "representativeness": _representativeness,
        "contradictions": _contradictions,
        "cell": run_cell,
        "widening": _widening,
        "paired": run_paired,
    }
)
"""The subcommands that read the whole context and return their CSV, by name."""


def _other(args: argparse.Namespace, context: Context, sink: TextIO) -> int:
    """Run any subcommand but `score`, writing to `sink`."""
    if args.command == "supervise":
        return _supervise(args, context)
    if args.command == "queue":
        return run_queue(args, context, sink)
    if args.command == "launch":
        sink.write(_launch(args, context))
    elif args.command == "merge":
        log_versions()
        sink.write(merge(named_run(args.run, context).experiment.holdout_seeds, args.scores))
    elif args.command == "likelihood":
        _likelihood(args, context, sink)
    elif args.command in _WHOLE:
        sink.write(_WHOLE[args.command](args, context))
    elif args.command in _NAMED:
        sink.write(_NAMED[args.command](args, named_run(args.run, context)))
    else:
        _compare(args, context, sink)
    return 0


def _launch(args: argparse.Namespace, context: Context) -> str:
    """Start the run, and return the command that watches its folder, one line.

    The named run defaults to the run id's entry, so `launch e1-4` launches `e1`.

    Raises:
        EvaluationError: If the run id is not a run id of record, the run has no paid arm, so
            `score --log` would refuse it, `--ceiling` comes without `--resume`, or as
            `resumable` and `launch`.
    """
    match = RUN_ID.fullmatch(args.run_id)
    if match is None or match["entry"] is None:
        msg = f"{args.run_id!r} is not a run id of record, such as e1-4"
        raise EvaluationError(msg)
    name = args.run or match["entry"]
    context = named_run(name, context)
    if not set(context.experiment.arms) & PAID_ARMS:
        msg = f"the run {name!r} has no paid arm, so it spends nothing to launch"
        raise EvaluationError(msg)
    if args.ceiling is not None and args.resume is None:
        msg = "--ceiling raises a resumed run's spend ceiling, so it needs --resume"
        raise EvaluationError(msg)
    raised = None
    if args.resume is not None and args.resume.is_file():
        holdouts = len(context.experiment.holdout_seeds)
        ceiling = None if args.ceiling is None else Ceiling(args.ceiling, holdouts)
        raised = resumable(args.resume, context.settings, ceiling, run=name)
    found = launch(
        args.run_id,
        name,
        root=runs_root(args, context),
        data_dir=args.data_dir,
        dry_run=args.dry_run,
        rehearse=args.rehearse,
        resume=args.resume,
        raised=raised,
        in_flight=args.in_flight,
        parallel_attempts=args.parallel_attempts,
        retries=args.retries,
        power=context.power,
        start=context.start,
    )
    logger.info("launch started=%s pid=%s command=%s", found.started, found.pid, found.command)
    return f"{found.watch}\n"


def _supervise(args: argparse.Namespace, context: Context) -> int:
    """Run the launched run's segments; return the last one's exit code."""
    named = named_run(args.run, context)
    return supervise(
        args.run_id,
        args.run,
        settings=named.settings,
        holdouts=len(named.experiment.holdout_seeds),
        root=args.runs_dir,
        data_dir=args.data_dir,
        rehearse=args.rehearse,
        resume=args.resume,
        ceiling=args.ceiling,
        in_flight=args.in_flight,
        parallel_attempts=args.parallel_attempts,
        retries=args.retries,
        segment=context.segment,
        sleep=context.sleep,
        power=context.power,
    )


def _compare(args: argparse.Namespace, context: Context, sink: TextIO) -> None:
    """Judge the scores of the run `args.run` and write the table to `sink`."""
    log_versions()
    named = named_run(args.run, context)
    compare(
        named.experiment,
        args.candidate,
        args.scores,
        sink,
        run=args.run,
        level=named.settings.guidance,
        beside=args.beside,
        beside_arm=args.beside_arm,
    )


def _likelihood(args: argparse.Namespace, context: Context, sink: TextIO) -> None:
    """Score the run's candidates by their BKB likelihood, write the per-cell CSV, log the gate.

    Each `--candidates` file is read and checked in turn, as the gate consumes it, so one file's
    lines are held at a time. A single file's `run` must be the named run; a sliced run's files
    name their slices' runs, each a registered run with the named run's configuration but for its
    spend ceiling, over holdouts among the named run's (`_slice`).

    Raises:
        EvaluationError: If a single file is another run's, a sliced run's file is a run that is
            not a slice of the named run, a schema-1 file is read for a run of other data, or a
            schema-2, schema-3 or schema-4 file's data digest is not the run's data's.
        CandidatesFormatError: If a file is not a candidates file.
    """
    named = named_run(args.run, context)
    paths: list[Path] = args.candidates
    single = len(paths) == 1
    pending = [candidates_file(paths[0], args.run, named.dataset, single=single)]
    data = load(named.dataset, data_dir(args), named)
    log_experiment(args.run, named.experiment, context.models, frame=data.frame.name)

    def files() -> Iterator[HoldoutCandidates]:
        for index, path in enumerate(paths):
            body, candidates = (
                pending.pop()
                if index == 0
                else candidates_file(path, args.run, named.dataset, single=single)
            )
            header = candidates.header
            if not single:
                _slice(str(header["run"]), args.run, named)
            if header["schema"] != 1 and header["data"] != data.digest:
                msg = (
                    f"the candidates file {path}'s data digest {header['data']!r} is not the "
                    f"run's {data.digest}"
                )
                raise EvaluationError(msg)
            logger.info(
                "candidates path=%s schema=%d sha256=%s",
                path,
                header["schema"],
                hashlib.sha256(body).hexdigest(),
            )
            yield candidates

    likelihood(named.experiment, data, files(), sink)


def _slice(name: str, run: str, whole: Context) -> None:
    """Refuse the run `name` unless it is a registered slice of `run`, whose context is `whole`.

    Raises:
        EvaluationError: If `name` is not registered, or is not `sliced` from `run`.
    """
    part = whole.runs.get(name)
    if part is None or not sliced(part, NamedRun(whole.experiment, whole.settings, whole.dataset)):
        msg = f"the candidates file is run {name!r}'s, which is not a slice of {run!r}"
        raise EvaluationError(msg)


def configure_logging() -> None:
    """Send INFO and higher, and every warning, to stderr; keep stdout for the CSV."""
    configure(quiet=(*QUIET_LOGGERS, *HTTP_LOGGERS))


if __name__ == "__main__":
    configure_logging()
    sys.exit(main())
