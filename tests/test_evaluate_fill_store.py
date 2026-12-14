"""`score --fills`: every kept arm's fill, stored at its `arm` line's sha256 as the run draws it."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import math
import os
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bko.baselines import bench as bench_module
from bko.baselines.bench import BenchSpec
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline
from bko.baselines.request import Method, Request
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import main
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import DIRECT_ARM, Experiment
from bko.evaluate.fill_store import FillsFile, kept_arm, read_fills
from bko.evaluate.filling import Filled, Logged
from bko.evaluate.named_runs import NamedRun
from bko.evaluate.rows import RowsFile
from bko.evaluate.rows_read import RowsLine, read_rows
from bko.evaluate.run import run
from bko.evaluate.run_folder import BKO, KEPT_FILLS, fields, read_folder
from tests._evaluate_bko_fixtures import NARROW, context, replica_script, score_argv, scripted
from tests._evaluate_fixtures import FAST_ARMS, GRADED, SMALL
from tests.test_evaluate_direct import SMALL_G2, g2_context
from tests.test_evaluate_panel import ONLY_CART, refusing_once, shorting
from tests.test_evaluate_rows import (
    BASELINE,
    BASELINE_ARMS,
    KINDS,
    Kind,
    filled,
    records,
    stored,
)
from tests.test_evaluate_shared import FORMAT, rescorer


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def scored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: Kind, *, fills: bool = True
) -> Path:
    """Run `score` over `kind`'s run into a folder, with `--fills` unless told not; return it.

    The folder holds `scores.csv` and `scores.log` as `run_folder` writes them.
    """
    replicas = kind.get("replicas", False)
    send = replica_script() if replicas else scripted()
    ctx = rescorer(**kind, send=send)
    folder = tmp_path / "run"
    folder.mkdir()
    argv = ["score", "--data-dir", str(tmp_path / "data")]
    if BKO & set(ctx.experiment.arms):
        argv += ["--log", str(folder / "calls.jsonl")]
        argv += ["--candidates", str(folder / "holdout-candidates.jsonl")]
    if fills:
        argv += ["--fills", str(folder / KEPT_FILLS)]
    out = io.StringIO()
    caplog.set_level(logging.INFO)
    caplog.clear()
    assert main(argv, context=ctx, out=out) == 0
    (folder / "scores.csv").write_text(out.getvalue(), encoding="utf-8")
    lines = "".join(FORMAT.format(record) + "\n" for record in caplog.records)
    (folder / "scores.log").write_text(lines, encoding="utf-8")
    return folder


def read_kept(folder: Path) -> dict[tuple[int, str], RowsLine]:
    """The folder's fills file, read back at run `e1`, the UCI frame and its header's data."""
    header = json.loads((folder / KEPT_FILLS).read_text(encoding="utf-8").splitlines()[0])
    return dict(
        read_fills(folder / KEPT_FILLS, run="e1", data=header["data"], frame=UCI_FRAME.name).lines
    )


def test_score_keeps_every_kept_fill_at_its_arm_lines_sha256(tmp_path, caplog):
    folder = scored(tmp_path, caplog, KINDS["baseline"])
    arms = read_folder(folder).arms
    found = read_kept(folder)
    holdouts = {holdout for holdout, _ in arms}
    assert set(found) == {(h, arm) for h in holdouts for arm in ("smote", "smote-replica")}
    for key, line in found.items():
        logged = fields(arms[key])
        assert (line.arm, line.sha256) == (key[1], logged["sha256"])
        assert sha256(line.csv.encode()).hexdigest() == line.sha256
        assert (str(line.attempt), str(line.added)) == (logged["attempt"], logged["added"])
    whole = sha256((folder / KEPT_FILLS).read_bytes()).hexdigest()
    assert f"fills path={folder / KEPT_FILLS} lines={len(found)} sha256={whole}" in caplog.messages
    assert (folder / KEPT_FILLS).stat().st_mode & 0o777 == 0o600


def test_score_keeps_a_shortfalls_partial_fill(tmp_path, caplog):
    arms = {"none": FAST_ARMS["none"], "cart": shorting(FAST_ARMS["cart"], last=True)}
    kind: Kind = {"experiment": ONLY_CART, "arms": arms}
    folder = scored(tmp_path, caplog, kind)
    logged = {key: line for key, line in read_folder(folder).arms.items() if key[1] == "cart"}
    assert logged
    assert all('"short": {' in line for line in logged.values())
    found = read_kept(folder)
    assert set(found) == set(logged)
    for key, line in found.items():
        arm = fields(logged[key])
        assert (str(line.attempt), str(line.added)) == (arm["attempt"], arm["added"])
        assert line.attempt == ONLY_CART.attempts


def kept_keys(path: Path, run: str) -> set[tuple[int, str]]:
    """The holdouts and arms the fills file at `path` keeps, read at `run` and its header's data."""
    header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    return set(read_fills(path, run=run, data=header["data"], frame=UCI_FRAME.name).lines)


def test_score_keeps_a_baselines_fills_beside_a_bko_arm(tmp_path, caplog):
    paid = dataclasses.replace(
        NARROW, arms=("none", "bko", "smote"), replica_arms=(), decontaminate=False
    )
    folder = scored(tmp_path, caplog, {"experiment": paid, "arms": BASELINE_ARMS})
    assert kept_keys(folder / KEPT_FILLS, "e1") == {(h, "smote") for h in paid.holdout_seeds}


def test_score_keeps_a_baselines_fills_beside_the_direct_arm(tmp_path):
    direct = dataclasses.replace(
        SMALL_G2, arms=("none", "smote", DIRECT_ARM), comparators=("none",), decontaminate=False
    )
    ctx, _ = g2_context()
    ctx = dataclasses.replace(ctx, runs={"g2": NamedRun(direct)}, arms=BASELINE_ARMS)
    path = tmp_path / KEPT_FILLS
    argv = ["score", "g2", "--candidates", str(tmp_path / "holdout-candidates.jsonl")]
    argv += ["--fills", str(path), "--data-dir", str(tmp_path / "data")]
    assert main(argv, context=ctx, out=io.StringIO()) == 0
    assert kept_keys(path, "g2") == {(h, "smote") for h in direct.holdout_seeds}


def test_score_keeps_a_baselines_fills_beside_a_bko_arm_and_the_direct_arm(tmp_path):
    ctx, _ = g2_context()
    send = scripted()
    mixed = dataclasses.replace(
        NARROW, arms=("none", "bko", DIRECT_ARM, "smote"), replica_arms=(), decontaminate=False
    )
    ctx = dataclasses.replace(ctx, experiment=mixed, arms=BASELINE_ARMS, send=lambda: send)
    path = tmp_path / KEPT_FILLS
    argv = score_argv(tmp_path / "calls.jsonl", tmp_path, "--fills", str(path))
    assert main(argv, context=ctx, out=io.StringIO()) == 0
    send.assert_consumed()
    assert kept_keys(path, "e1") == {(h, "smote") for h in mixed.holdout_seeds}


def test_the_harness_keeps_a_holdouts_fills_before_a_stop_between_holdouts_can_fire():
    light = dataclasses.replace(
        SMALL, arms=("none", "smote"), candidate="smote", comparators=(), replica_arms=()
    )
    events: list[str] = []
    run(
        GRADED,
        light,
        FAST_ARMS,
        on_holdout=lambda: events.append("on_holdout"),
        after=lambda seed, logged: events.append(f"after {seed}"),
        frame=UCI_FRAME,
        rows=(),
        source_name="",
    )
    assert events == [e for seed in light.holdout_seeds for e in (f"after {seed}", "on_holdout")]


def logged_fills(holdout: int, *names: str, added: pd.DataFrame | None = None) -> Logged:
    """A holdout's `Logged` holding one fill per name of `names`."""
    rows = added if added is not None else records(UCI_FRAME, 2)
    return Logged(None, [filled(rows, holdout=holdout, name=name) for name in names])


def test_the_writer_refuses_an_existing_path(tmp_path):
    path = tmp_path / KEPT_FILLS
    path.write_text("kept\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name)
    assert path.read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_the_writer_refuses_a_non_finite_value_and_keeps_the_holdouts_before(tmp_path, value):
    path = tmp_path / KEPT_FILLS
    bad = records(UCI_FRAME, 3)
    bad.loc[bad.index[-1], "oldpeak"] = value
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, "smote"))
        with pytest.raises(IdentityError, match="non-finite"):
            store.write_logged(1, logged_fills(1, "smote", added=bad))
        assert store.done() == (1, sha256(path.read_bytes()).hexdigest())
    found = read_fills(path, run="e1", data="d", frame=UCI_FRAME.name)
    assert set(found.lines) == {(0, "smote")}
    assert found.sha256 == sha256(path.read_bytes()).hexdigest()


def test_the_writer_creates_the_file_0600(tmp_path):
    path = tmp_path / KEPT_FILLS
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, "smote"))
    assert path.stat().st_mode & 0o777 == 0o600


def failing_fsync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every later `os.fsync` raise `OSError`, as a full disk does."""

    def fsync(descriptor: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", fsync)


def fills_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The WARNING messages that start with `fills `."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith("fills ")
    ]


def test_a_failed_fills_write_is_a_warning_and_keeps_the_holdouts_written_before(
    tmp_path, caplog, monkeypatch
):
    caplog.set_level(logging.INFO, logger="bko.evaluate")
    path = tmp_path / KEPT_FILLS
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, "smote"))
        written = path.read_bytes()
        failing_fsync(monkeypatch)
        store.write_logged(1, logged_fills(1, "smote"))
        monkeypatch.undo()
        store.write_logged(2, logged_fills(2, "smote"))
        assert store.done() == (1, sha256(written).hexdigest())
    assert path.read_bytes() == written
    assert set(read_fills(path, run="e1", data="d", frame=UCI_FRAME.name).lines) == {(0, "smote")}
    assert fills_warnings(caplog) == [
        f"fills unwritten holdout=1 path={path} error=OSError: [Errno 28] No space left on device"
    ]


def test_a_fills_file_whose_first_write_fails_is_removed(tmp_path, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="bko.evaluate")
    path = tmp_path / KEPT_FILLS
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        failing_fsync(monkeypatch)
        store.write_logged(0, logged_fills(0, "smote"))
        monkeypatch.undo()
        store.write_logged(1, logged_fills(1, "smote"))
        assert store.done() is None
    assert not path.exists()
    assert fills_warnings(caplog) == [
        f"fills unwritten holdout=0 path={path} error=OSError: [Errno 28] No space left on device"
    ]


def test_a_fills_path_another_process_creates_is_a_warning_and_left_as_it_is(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="bko.evaluate")
    path = tmp_path / KEPT_FILLS
    late = FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name)
    path.write_text("kept\n", encoding="utf-8")
    with late:
        late.write_logged(0, logged_fills(0, "smote"))
        assert late.done() is None
    assert path.read_text(encoding="utf-8") == "kept\n"
    (warning,) = fills_warnings(caplog)
    assert warning.startswith(f"fills unwritten holdout=0 path={path} error=FileExistsError: ")


def test_a_score_whose_fills_write_fails_still_scores_and_rows_draws_the_rest(
    tmp_path, caplog, monkeypatch
):
    write = RowsFile.write

    def full(self: RowsFile, holdout: int, fills: list[Filled], **kwargs: Any) -> int:
        if self.label == "fills" and holdout == 1:
            raise OSError(28, "No space left on device")
        return write(self, holdout, fills, **kwargs)

    monkeypatch.setattr(RowsFile, "write", full)
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    monkeypatch.undo()
    assert (folder / "scores.csv").read_text(encoding="utf-8").startswith("holdout,")
    path = folder / KEPT_FILLS
    assert fills_warnings(caplog) == [
        f"fills unwritten holdout=1 path={path} error=OSError: [Errno 28] No space left on device"
    ]
    assert {holdout for holdout, _ in read_kept(folder)} == {0}
    spy = HoldoutSpy(FAST_ARMS["cart"])
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(spy))[0] == 0
    assert set(spy.holdouts) == {1}
    stores_the_arm_lines(tmp_path, folder)


@pytest.mark.parametrize("kind", ["real", "replicas"])
def test_regenerated_bko_and_real_arms_are_not_kept(tmp_path, caplog, kind):
    folder = scored(tmp_path, caplog, KINDS[kind])
    assert not (folder / KEPT_FILLS).exists()
    assert f"fills none path={folder / KEPT_FILLS}" in caplog.messages
    assert "fills off" not in caplog.messages


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("smote", True),
        ("smote-replica", True),
        ("none", False),
        ("class-weight", False),
        ("prior-shift", False),
        ("real", False),
        ("bko", False),
        ("bko-replica", False),
        ("bko-direct", False),
        ("bko-direct-replica", False),
    ],
)
def test_kept_arm_names_every_arm_a_reader_cannot_rebuild(tmp_path, name, kept):
    assert kept_arm(name) is kept
    with FillsFile(tmp_path / KEPT_FILLS, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, name))
        assert (store.done() is not None) is kept


@pytest.mark.parametrize(
    ("field", "value"), [("run", "e2"), ("data", "other"), ("frame", "synthea")]
)
def test_read_fills_refuses_a_header_of_another_run_data_or_frame(tmp_path, field, value):
    path = tmp_path / KEPT_FILLS
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, "smote"))
    header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert header == {
        "kind": "header",
        "schema": 1,
        "role": "fills",
        "run": "e1",
        "data": "d",
        "frame": UCI_FRAME.name,
    }
    identity = {"run": "e1", "data": "d", "frame": UCI_FRAME.name, field: value}
    with pytest.raises(
        IdentityError, match=f"^the fills file {re.escape(str(path))} names the {field}"
    ):
        read_fills(path, **identity)


def test_read_fills_refuses_a_rows_store(tmp_path):
    path = tmp_path / "rows.jsonl"
    header = {"kind": "header", "schema": 1, "run": "e1", "data": "d", "frame": UCI_FRAME.name}
    path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    with pytest.raises(
        IdentityError, match=f"^the fills file {re.escape(str(path))} names the role None"
    ):
        read_fills(path, run="e1", data="d", frame=UCI_FRAME.name)


def test_an_existing_fills_path_is_refused_before_any_download(tmp_path):
    ctx, opener = context(scripted(), arms=BASELINE_ARMS)
    ctx = dataclasses.replace(ctx, experiment=BASELINE)
    path = tmp_path / KEPT_FILLS
    path.write_text("kept\n", encoding="utf-8")
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fills", str(path)]
    out = io.StringIO()
    assert main(argv, context=ctx, out=out) == 2
    assert out.getvalue() == ""
    assert opener.calls == []
    assert path.read_text(encoding="utf-8") == "kept\n"


def test_score_without_fills_logs_fills_off(tmp_path, caplog):
    folder = scored(tmp_path, caplog, KINDS["baseline"], fills=False)
    assert not (folder / KEPT_FILLS).exists()
    assert "fills off" in caplog.messages
    assert not [m for m in caplog.messages if m.startswith("fills none")]


def test_a_fills_file_score_cannot_read_back_is_a_warning_and_the_scores_still_go_out(
    tmp_path, caplog, monkeypatch
):
    def unreadable(self: FillsFile) -> tuple[int, str] | None:
        raise PermissionError(13, "Permission denied", str(self.path))

    monkeypatch.setattr(FillsFile, "done", unreadable)
    folder = scored(tmp_path, caplog, KINDS["baseline"])
    assert (folder / "scores.csv").read_text(encoding="utf-8").startswith("holdout,")
    path = folder / KEPT_FILLS
    warning = f"fills path={path} unread error=PermissionError: [Errno 13] Permission denied: "
    assert [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "fills " in r.getMessage()
    ] == [f"{warning}'{path}'"]
    assert not [
        m for m in caplog.messages if m.startswith(("fills none", f"fills path={path} lines="))
    ]


def test_a_fills_path_whose_directory_is_missing_is_refused_before_any_download(tmp_path):
    ctx, opener = context(scripted(), arms=BASELINE_ARMS)
    ctx = dataclasses.replace(ctx, experiment=BASELINE)
    path = tmp_path / "missing" / KEPT_FILLS
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fills", str(path)]
    out = io.StringIO()
    assert main(argv, context=ctx, out=out) == 2
    assert out.getvalue() == ""
    assert opener.calls == []
    assert not path.parent.exists()


class StoppedError(Exception):
    """The stop a runner raises in the middle of a run."""


def test_a_score_stopped_after_the_fills_file_exists_logs_fills_partial(tmp_path, caplog):
    def stopping(train: pd.DataFrame, request: Request) -> Baseline:
        fill = CURRENT_FILL.get()
        if fill is not None and fill.holdout == 1:
            raise StoppedError
        return FAST_ARMS["cart"](train, request)

    ctx = rescorer(**cart_kind(stopping))
    path = tmp_path / KEPT_FILLS
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fills", str(path)]
    caplog.set_level(logging.INFO)
    with pytest.raises(StoppedError):
        main(argv, context=ctx, out=io.StringIO())
    assert fills_warnings(caplog) == [f"fills partial path={path} holdouts=1"]
    assert {holdout for holdout, _ in read_kept(tmp_path)} == {0}


def test_a_fills_path_another_flag_names_is_refused_before_any_download(tmp_path):
    ctx, opener = context(scripted())
    log = tmp_path / "calls.jsonl"
    argv = score_argv(log, tmp_path, "--fills", str(log))
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert opener.calls == []
    assert not log.exists()


CART = dataclasses.replace(ONLY_CART, replica_arms=("cart",), decontaminate=False)
"""A run whose kept arm, CART, fits a synthesizer for its gap and its replica fill."""


def fitting(train: pd.DataFrame, request: Request) -> Baseline:
    """A runner that fails the test if a reader fits it."""
    msg = "a kept fill was fit again"
    raise AssertionError(msg)


class HoldoutSpy:
    """A runner that records each call's holdout and answers through `runner`."""

    def __init__(self, runner: Runner) -> None:
        self.runner = runner
        self.holdouts: list[int] = []

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        fill = CURRENT_FILL.get()
        assert fill is not None
        self.holdouts.append(fill.holdout)
        return self.runner(train, request)


def cart_kind(cart: Runner, experiment: Experiment = CART) -> Kind:
    """`experiment`'s keywords, with `cart` answering CART."""
    return {"experiment": experiment, "arms": {"none": FAST_ARMS["none"], "cart": cart}}


def edit_fills(folder: Path, edit: Callable[[dict[str, object]], None]) -> None:
    """Apply `edit` to every line of the folder's fills file, header first, and write it back."""
    path = folder / KEPT_FILLS
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        edit(line)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def drop_holdout(folder: Path, holdout: int, arm: str | None = None) -> None:
    """Delete `holdout`'s fill line of `arm`, or every fill line of it, from the fills file."""
    path = folder / KEPT_FILLS
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

    def dropped(line: dict[str, object]) -> bool:
        return line.get("holdout") == holdout and (arm is None or line.get("arm") == arm)

    kept = [line for line in lines if not dropped(json.loads(line))]
    path.write_text("".join(kept), encoding="utf-8")


def stores_the_arm_lines(tmp_path: Path, folder: Path) -> dict[tuple[int, str], RowsLine]:
    """The `rows` store's lines, once each is the one its `arm` line logs."""
    arms = read_folder(folder).arms
    found = read_rows(tmp_path / "rows.jsonl").lines
    assert set(found) == set(arms)
    for key, line in found.items():
        logged = fields(arms[key])
        assert (line.sha256, str(line.attempt), str(line.added)) == (
            logged["sha256"],
            logged["attempt"],
            logged["added"],
        )
    return dict(found)


def test_rows_over_kept_fills_stores_every_fill_with_every_fit_raising(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    kept = read_kept(folder)
    assert {arm for _, arm in kept} == {"cart", "cart-replica"}
    caplog.clear()
    code, text = stored(tmp_path, folder, **cart_kind(fitting))
    assert code == 0
    assert text == (folder / "scores.csv").read_text(encoding="utf-8")
    stores_the_arm_lines(tmp_path, folder)
    whole = sha256((folder / KEPT_FILLS).read_bytes()).hexdigest()
    assert (
        f"rows fills path={folder / KEPT_FILLS} lines={len(kept)} sha256={whole}" in caplog.messages
    )
    for holdout, arm in kept:
        assert f"rows source holdout={holdout} arm={arm} from=kept" in caplog.messages
    assert not [m for m in caplog.messages if m.endswith(" from=drawn")]
    assert used_line(caplog) == (logging.INFO, f"rows fills used kept={len(kept)} drawn=0 unused=0")


def used_line(caplog: pytest.LogCaptureFixture) -> tuple[int, str]:
    """The level and message of the one `rows fills used` line."""
    (found,) = [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith("rows fills used ")
    ]
    return found


def test_a_kept_fill_rows_never_reads_is_counted_unused_in_a_warning(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    kept = read_kept(folder)
    path = folder / KEPT_FILLS
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    stale = json.loads(lines[-1])
    stale["holdout"] = 7
    path.write_text("".join(lines) + json.dumps(stale) + "\n", encoding="utf-8")
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting))[0] == 0
    found = f"rows fills used kept={len(kept)} drawn=0 unused=1"
    assert used_line(caplog) == (logging.WARNING, found)


def flip(line: dict[str, object]) -> None:
    """Change one digit of the line's last CSV row."""
    csv = str(line["csv"])
    at = csv.rstrip("\n").rfind(",") + 1
    line["csv"] = csv[:at] + ("1" if csv[at] == "0" else "0") + csv[at + 1 :]


def resealed(line: dict[str, object]) -> None:
    """`flip`, with the line's sha256 recomputed over the altered bytes."""
    flip(line)
    line["sha256"] = sha256(str(line["csv"]).encode()).hexdigest()


def later(line: dict[str, object]) -> None:
    """Name the attempt after the line's own."""
    line["attempt"] = int(str(line["attempt"])) + 1


def unhashed(line: dict[str, object], arm: str) -> str:
    """The error for a kept line whose csv does not hash to its sha256."""
    return f"holdout 1's cart csv does not hash to its sha256 {line['sha256']}"


def unbound(line: dict[str, object], arm: str) -> str:
    """The error for a kept line whose attempt, count or sha256 is not its `arm` line's."""
    stored = tuple(str(line[name]) for name in ("holdout", "arm", "attempt", "added", "sha256"))
    return f"the stored fill {stored} is not its arm line {arm!r}"


@pytest.mark.parametrize(
    ("alter", "message"),
    [(flip, unhashed), (resealed, unbound), (later, unbound)],
    ids=["flipped-byte", "resealed-sha256", "attempt"],
)
def test_an_altered_kept_fill_exits_3(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    alter: Callable[[dict[str, object]], None],
    message: Callable[[dict[str, object], str], str],
) -> None:
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    altered: list[dict[str, object]] = []

    def edit(line: dict[str, object]) -> None:
        if (line.get("holdout"), line.get("arm")) == (1, "cart"):
            alter(line)
            altered.append(line)

    edit_fills(folder, edit)
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting)) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == message(altered[0], read_folder(folder).arms[1, "cart"])
    assert {holdout for holdout, _ in read_rows(tmp_path / "rows.jsonl").lines} == {0}


def test_a_kept_fill_under_another_runs_header_exits_3(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))

    def edit(line: dict[str, object]) -> None:
        if line.get("kind") == "header":
            line["run"] = "e2"

    edit_fills(folder, edit)
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting)) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == f"the fills file {folder / KEPT_FILLS} names the run 'e2', not 'e1'"
    assert not (tmp_path / "rows.jsonl").exists()


def test_a_fills_file_that_is_not_utf8_exits_3(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    path = folder / KEPT_FILLS
    path.write_bytes(path.read_bytes() + b"\xff\n")
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting)) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == f"{path} is not UTF-8"
    assert not (tmp_path / "rows.jsonl").exists()


def test_a_folder_without_kept_fills_rebuilds_by_drawing(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]), fills=False)
    spy = HoldoutSpy(FAST_ARMS["cart"])
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(spy))[0] == 0
    assert sorted(set(spy.holdouts)) == [0, 1]
    stores_the_arm_lines(tmp_path, folder)
    assert f"rows fills none path={folder / KEPT_FILLS}" in caplog.messages
    for holdout in (0, 1):
        for arm in ("cart", "cart-replica"):
            assert f"rows source holdout={holdout} arm={arm} from=drawn" in caplog.messages
    assert used_line(caplog) == (logging.INFO, "rows fills used kept=0 drawn=4 unused=0")


def test_rows_draws_only_the_holdout_that_keeps_none(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    drop_holdout(folder, 1)
    spy = HoldoutSpy(FAST_ARMS["cart"])
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(spy))[0] == 0
    assert spy.holdouts
    assert set(spy.holdouts) == {1}
    stores_the_arm_lines(tmp_path, folder)
    assert "rows source holdout=0 arm=cart from=kept" in caplog.messages
    assert "rows source holdout=1 arm=cart from=drawn" in caplog.messages
    assert used_line(caplog) == (logging.INFO, "rows fills used kept=2 drawn=2 unused=0")


def test_rows_draws_only_the_replica_a_holdout_does_not_keep(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    drop_holdout(folder, 1, "cart-replica")
    spy = HoldoutSpy(FAST_ARMS["cart"])
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(spy))[0] == 0
    assert spy.holdouts
    assert set(spy.holdouts) == {1}
    stores_the_arm_lines(tmp_path, folder)
    assert "rows source holdout=1 arm=cart from=kept" in caplog.messages
    assert "rows source holdout=1 arm=cart-replica from=drawn" in caplog.messages


def test_a_kept_partial_fill_is_stored_with_its_attempt_and_row_count(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(shorting(FAST_ARMS["cart"], last=True), ONLY_CART))
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting, ONLY_CART))[0] == 0
    found = stores_the_arm_lines(tmp_path, folder)
    arms = read_folder(folder).arms
    for key, line in found.items():
        if key[1] == "cart":
            assert line.attempt == ONLY_CART.attempts
            assert '"short": {' in arms[key]


def test_a_kept_fill_at_a_later_attempt_replays_its_refusals(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(refusing_once(FAST_ARMS["cart"])))
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting))[0] == 0
    found = stores_the_arm_lines(tmp_path, folder)
    assert {line.attempt for key, line in found.items() if key[1] != "none"} == {2}
    replays = sorted(m for m in caplog.messages if m.startswith("replay "))
    assert replays == sorted(
        f"replay holdout={holdout} arm={arm} attempt=1"
        for holdout in (0, 1)
        for arm in ("cart", "cart-replica")
    )
    assert not [m for m in caplog.messages if m.startswith("retry ")]


BENCH_CART = BenchSpec("cart", "cpu", fit_timeout=1.0, draw_timeout=1.0, batch=1, limit=1)
"""CART as a comparator outside the lock, for a `rows` that must not fit it."""


def test_rows_never_fits_a_bench_arm(tmp_path, caplog, monkeypatch):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    drop_holdout(folder, 1, "cart-replica")
    monkeypatch.setattr(bench_module, "BENCH", {Method.CART: BENCH_CART})
    caplog.clear()
    assert stored(tmp_path, folder, **cart_kind(fitting)) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == (
        "holdout 1's cart-replica is a comparator outside the lock with no kept fill in"
        f" {folder / KEPT_FILLS}; rows never fits one"
    )
