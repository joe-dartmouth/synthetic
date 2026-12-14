"""`score --fills`: every kept arm's fill, stored at its `arm` line's sha256 as the run draws it."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import math
from hashlib import sha256
from pathlib import Path

import pytest

from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import main
from bko.evaluate.errors import IdentityError
from bko.evaluate.fill_store import FILLS, FillsFile, kept_arm, read_fills
from bko.evaluate.filling import Logged
from bko.evaluate.rows_read import RowsLine
from bko.evaluate.run_folder import BKO, fields, read_folder
from tests._evaluate_bko_fixtures import context, replica_script, score_argv, scripted
from tests._evaluate_fixtures import FAST_ARMS
from tests.test_evaluate_panel import ONLY_CART, shorting
from tests.test_evaluate_rows import BASELINE, BASELINE_ARMS, KINDS, Kind, filled, records
from tests.test_evaluate_shared import FORMAT, rescorer


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def scored(tmp_path: Path, caplog, kind: Kind, *, fills: bool = True) -> Path:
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
        argv += ["--fills", str(folder / FILLS)]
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
    header = json.loads((folder / FILLS).read_text(encoding="utf-8").splitlines()[0])
    return dict(read_fills(folder / FILLS, run="e1", data=header["data"], frame=UCI_FRAME.name))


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
    whole = sha256((folder / FILLS).read_bytes()).hexdigest()
    assert f"fills path={folder / FILLS} lines={len(found)} sha256={whole}" in caplog.messages
    assert (folder / FILLS).stat().st_mode & 0o777 == 0o600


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


def logged_fills(holdout: int, *names: str, added=None) -> Logged:
    """A holdout's `Logged` holding one fill per name of `names`."""
    rows = added if added is not None else records(UCI_FRAME, 2)
    return Logged(None, [filled(rows, holdout=holdout, name=name) for name in names])


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_the_writer_refuses_an_existing_path_a_non_finite_value_and_writes_0600(tmp_path, value):
    path = tmp_path / FILLS
    path.write_text("kept\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name)
    path.unlink()
    late = FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name)
    path.write_text("kept\n", encoding="utf-8")
    with late, pytest.raises(FileExistsError):
        late.write_logged(0, logged_fills(0, "smote"))
    assert path.read_text(encoding="utf-8") == "kept\n"
    path.unlink()
    bad = records(UCI_FRAME, 3)
    bad.loc[bad.index[-1], "oldpeak"] = value
    with FillsFile(path, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, "smote"))
        with pytest.raises(IdentityError, match="non-finite"):
            store.write_logged(1, logged_fills(1, "smote", added=bad))
        assert store.done() == (1, sha256(path.read_bytes()).hexdigest())
    assert set(read_fills(path, run="e1", data="d", frame=UCI_FRAME.name)) == {(0, "smote")}
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("kind", ["real", "replicas"])
def test_regenerated_bko_and_real_arms_are_not_kept(tmp_path, caplog, kind):
    folder = scored(tmp_path, caplog, KINDS[kind])
    assert not (folder / FILLS).exists()
    assert "fills none" in caplog.messages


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
    with FillsFile(tmp_path / FILLS, run="e1", data="d", frame=UCI_FRAME.name) as store:
        store.write_logged(0, logged_fills(0, name))
        assert (store.done() is not None) is kept


@pytest.mark.parametrize(
    ("field", "value"), [("run", "e2"), ("data", "other"), ("frame", "synthea")]
)
def test_read_fills_refuses_a_header_of_another_run_data_or_frame(tmp_path, field, value):
    path = tmp_path / FILLS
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
    with pytest.raises(IdentityError, match=f"the fills file names the {field}"):
        read_fills(path, **identity)


def test_read_fills_refuses_a_rows_store(tmp_path):
    path = tmp_path / "rows.jsonl"
    header = {"kind": "header", "schema": 1, "run": "e1", "data": "d", "frame": UCI_FRAME.name}
    path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    with pytest.raises(IdentityError, match="the fills file names the role None"):
        read_fills(path, run="e1", data="d", frame=UCI_FRAME.name)


def test_an_existing_fills_path_is_refused_before_any_download(tmp_path):
    ctx, opener = context(scripted(), arms=BASELINE_ARMS)
    ctx = dataclasses.replace(ctx, experiment=BASELINE)
    path = tmp_path / FILLS
    path.write_text("kept\n", encoding="utf-8")
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fills", str(path)]
    out = io.StringIO()
    assert main(argv, context=ctx, out=out) == 2
    assert out.getvalue() == ""
    assert opener.calls == []
    assert path.read_text(encoding="utf-8") == "kept\n"


def test_score_without_fills_logs_fills_none(tmp_path, caplog):
    folder = scored(tmp_path, caplog, KINDS["baseline"], fills=False)
    assert not (folder / FILLS).exists()
    assert "fills none" in caplog.messages


def test_a_fills_path_another_flag_names_is_refused_before_any_download(tmp_path):
    ctx, opener = context(scripted())
    log = tmp_path / "calls.jsonl"
    argv = score_argv(log, tmp_path, "--fills", str(log))
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert opener.calls == []
    assert not log.exists()
