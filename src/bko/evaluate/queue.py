"""`queue run` and `queue status`: run registered free run families through their stages here.

`queue run <tag> <run>=<first-folder-id>... --cpus N --gpus N` plans each request's jobs through
`queue_jobs.plan` and runs them through `queue_runner.run` under the tag `runs/queue/<tag>/`,
resuming the tag when it exists; `queue status <tag>` prints its jobs as CSV (`queue_state.status`).
ADR `tooling/run-queue` records the design.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection
from pathlib import Path
from typing import TextIO

from bko.datasets.run_folders import runs_dir_argument
from bko.evaluate import queue_runner, runtime
from bko.evaluate.context import Context
from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_jobs import Job, plan
from bko.evaluate.queue_state import load, status, tag_directory
from bko.evaluate.run_context import runs_root


def request(text: str) -> tuple[str, str]:
    """A request, `<run>=<first-folder-id>`, as its run and id.

    Raises:
        argparse.ArgumentTypeError: If `text` is not two nonempty parts around one `=`.
    """
    run, sign, first = text.partition("=")
    if not sign or not run or not first or "=" in first:
        msg = f"{text!r} is not <run>=<first-folder-id>, such as e23-thin=e23-4"
        raise argparse.ArgumentTypeError(msg)
    return run, first


def gpu_slots(text: str) -> int:
    """`--gpus`' type: zero or more slots.

    Raises:
        argparse.ArgumentTypeError: If `text` is not a whole number at or above 0.
    """
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        msg = f"{text!r} is not a GPU slot count, 0 or more"
        raise argparse.ArgumentTypeError(msg)
    return value


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `queue` and its `run` and `status` actions to `commands`."""
    queuing = commands.add_parser(
        "queue", help="run registered free run families through their stages on this machine"
    )
    actions = queuing.add_subparsers(dest="action", required=True)
    running = actions.add_parser("run", help="run or resume a tag's jobs")
    running.add_argument("tag", help="the queue's name; its state is runs/queue/<tag>/")
    running.add_argument(
        "requests",
        type=request,
        nargs="+",
        metavar="RUN=ID",
        help="a whole free registered run and its first folder id",
    )
    running.add_argument(
        "--cpus", type=runtime.count, required=True, help="the cores the queue holds"
    )
    running.add_argument(
        "--gpus", type=gpu_slots, required=True, help="the GPU slots the queue holds"
    )
    running.add_argument(
        "--data-dir", type=Path, default=None, help="the data root every job reads"
    )
    showing = actions.add_parser("status", help="print a tag's jobs as CSV")
    showing.add_argument("tag", help="the queue's name")
    for action in (running, showing):
        action.add_argument(
            "--runs-dir",
            type=runs_dir_argument,
            default=None,
            help="the run folders' root; default: runs/ beside the code",
        )


def run_queue(args: argparse.Namespace, context: Context, sink: TextIO) -> int:
    """Run `queue run` or `queue status`, writing `status`'s CSV to `sink`; the exit code.

    Raises:
        EvaluationError: If `status` names a tag that does not exist, or as `queue_runner.run`.
    """
    root = runs_root(args, context)
    if args.action == "status":
        directory = tag_directory(root, args.tag)
        state = load(directory)
        if state is None:
            msg = f"no queue tag {args.tag} under {directory.parent}"
            raise EvaluationError(msg)
        sink.write(status(state))
        return 0
    requests: list[tuple[str, str]] = args.requests

    def planner(complete: Collection[str]) -> list[Job]:
        return plan(
            requests,
            cpus=args.cpus,
            runs_dir=root,
            data_dir=args.data_dir,
            runs=context.runs,
            complete=complete,
        )

    return queue_runner.run(
        args.tag,
        requests,
        cpus=args.cpus,
        gpus=args.gpus,
        runs_dir=root,
        planner=planner,
        data_dir=args.data_dir,
    )
