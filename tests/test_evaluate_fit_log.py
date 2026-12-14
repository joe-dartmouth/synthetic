"""`score --fits`: one provenance line per comparator fit, and the refusals around a bench run."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from pathlib import Path

import pytest

from bko.baselines import bench as bench_module
from bko.baselines.bench import BenchSpec, bench_method
from bko.baselines.methods import Runner
from bko.baselines.request import Method
from bko.core.child import ChildTimeoutError
from bko.evaluate import fit_log
from bko.evaluate.__main__ import main
from bko.evaluate.errors import EvaluationError
from bko.evaluate.fit_log import FIELDS, FitsFile, power
from tests._bench_fixtures import LOG_TEXT, FakeTool, bench_root, opener, weights
from tests._evaluate_fixtures import FAST_ARMS
from tests.test_evaluate_fill_store import CART
from tests.test_evaluate_shared import rescorer


SPEC = BenchSpec(
    "cart", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=4000, weights=(weights(),)
)
"""CART's arm as a comparator outside the lock, with one pinned weights file."""


@pytest.fixture
def bench_cart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make CART a bench method, its environment under `tmp_path`'s `bench/`, on mains power
    with nothing holding the machine awake."""
    monkeypatch.setattr(bench_module, "BENCH", {Method.CART: SPEC})
    monkeypatch.setattr(bench_module, "bench_root", lambda: tmp_path / "bench")
    monkeypatch.setattr(fit_log, "power", lambda: "mains")
    monkeypatch.setattr(fit_log, "held_awake", NotHeld)


class NotHeld:
    def __init__(self, platform: str | None = None) -> None:
        pass

    def __enter__(self) -> str:
        return "none"

    def __exit__(self, *exc: object) -> None:
        return None


def score(
    tmp_path: Path, tool: FakeTool, *, fits: bool = True, arm: Runner | None = None
) -> tuple[int, Path]:
    """Run `score` over CART's run with `tool` as CART's child; return its exit code and folder."""
    cart = arm or bench_method(
        SPEC,
        spawn=tool,
        root=bench_root(tmp_path, "cart"),
        data_dir=tmp_path / "weights",
        open_url=opener(b"weights bytes"),
    )
    ctx = rescorer(experiment=CART, arms={"none": FAST_ARMS["none"], "cart": cart})
    folder = tmp_path / "run"
    folder.mkdir()
    argv = ["score", "--data-dir", str(tmp_path / "data")]
    if fits:
        argv += ["--fits", str(folder / "fits.jsonl")]
    return main(argv, context=ctx, out=io.StringIO()), folder


def test_each_fit_writes_one_line_with_every_provenance_field(tmp_path, bench_cart):
    tool = FakeTool()
    code, folder = score(tmp_path, tool)
    assert code == 0
    lines = [json.loads(line) for line in (folder / "fits.jsonl").read_text().splitlines()]
    assert len(lines) == len(tool.spawned) == 2 * len(CART.holdout_seeds)
    assert [(line["holdout"], line["fill"]) for line in lines] == [
        (holdout, fill) for holdout in CART.holdout_seeds for fill in ("gap", "replica")
    ]
    sha256 = hashlib.sha256(b"weights bytes").hexdigest()
    for line in lines:
        assert list(line) == list(FIELDS)
        assert (line["kind"], line["arm"], line["tool"]) == ("fit", "cart", "cart")
        assert (line["power"], line["awake"], line["device"]) == ("mains", "none", "cpu")
        assert line["weights"] == [
            {
                "source": "fake-weights",
                "revision": "0123abcd",
                "file": "model.bin",
                "sha256": sha256,
            }
        ]
        assert line["fit_seconds"] == pytest.approx(2.5)
        assert line["kept_rows"] > 0
        assert line["short"] is None
        assert isinstance(line["seed"], int)
    assert (folder / "fits.jsonl").stat().st_mode & 0o777 == 0o600


def test_a_bench_arm_without_fits_is_refused(tmp_path, bench_cart, caplog):
    tool = FakeTool()
    code, _ = score(tmp_path, tool, fits=False)
    assert code == 2
    assert "--fits is required: the arms ['cart'] are comparators outside the lock" in caplog.text
    assert tool.spawned == []


def test_fits_without_a_bench_arm_is_refused(tmp_path, caplog):
    code, folder = score(tmp_path, FakeTool(), arm=FAST_ARMS["cart"])
    assert code == 2
    assert "--fits needs a comparator arm outside the lock" in caplog.text
    assert not (folder / "fits.jsonl").exists()


def test_an_existing_fits_file_is_refused(tmp_path, bench_cart, caplog):
    tool = FakeTool()
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "fits.jsonl").write_text("theirs", encoding="utf-8")
    cart = bench_method(
        SPEC,
        spawn=tool,
        root=bench_root(tmp_path, "cart"),
        data_dir=tmp_path / "weights",
        open_url=opener(b"weights bytes"),
    )
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fits", str(folder / "fits.jsonl")]
    ctx = rescorer(experiment=CART, arms={"none": FAST_ARMS["none"], "cart": cart})
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert (folder / "fits.jsonl").read_text(encoding="utf-8") == "theirs"
    assert tool.spawned == []


def test_a_bench_arm_is_refused_on_battery(tmp_path, bench_cart, monkeypatch, caplog):
    monkeypatch.setattr(fit_log, "power", lambda: "battery")
    tool = FakeTool()
    code, folder = score(tmp_path, tool)
    assert code == 2
    assert "refuses to fit a comparator on battery power" in caplog.text
    assert tool.spawned == []
    assert not (folder / "fits.jsonl").exists()


def test_an_unreadable_power_source_is_refused(tmp_path, bench_cart, monkeypatch, caplog):
    monkeypatch.setattr(fit_log, "power", lambda: None)
    code, _ = score(tmp_path, FakeTool())
    assert code == 2
    assert "cannot read whether the machine runs on battery" in caplog.text


@pytest.mark.parametrize(("found", "expected"), [(True, "battery"), (False, "mains"), (None, None)])
def test_power_on_macos_reads_pmset(found, expected):
    assert power(platform="darwin", battery=lambda: found) == expected


def test_power_elsewhere_reads_the_batteries_under_power_supply(tmp_path):
    assert power(platform="linux", supply=tmp_path / "absent") == "none-present"
    (tmp_path / "AC").mkdir()
    assert power(platform="linux", supply=tmp_path) == "none-present"
    (tmp_path / "BAT0").mkdir()
    (tmp_path / "BAT0" / "status").write_text("Charging\n", encoding="utf-8")
    assert power(platform="linux", supply=tmp_path) == "mains"
    (tmp_path / "BAT0" / "status").write_text("Discharging\n", encoding="utf-8")
    assert power(platform="linux", supply=tmp_path) == "battery"


def test_the_file_writes_each_record_as_it_is_added(tmp_path):
    path = tmp_path / "fits.jsonl"
    record = {name: None for name in FIELDS if name not in {"kind", "power", "awake"}}
    with FitsFile(path, power="mains", awake="caffeinate") as fits:
        fits.add({**record, "holdout": 3, "fill": "gap", "arm": "cart"})
        first = path.read_text(encoding="utf-8")
    [line] = [json.loads(text) for text in first.splitlines()]
    assert line == {**record, "kind": "fit", "holdout": 3, "fill": "gap", "arm": "cart"} | {
        "power": "mains",
        "awake": "caffeinate",
    }
    assert path.read_text(encoding="utf-8") == first


def test_a_failed_fit_leaves_its_line_and_stops_the_run(tmp_path, bench_cart, caplog):
    tool = FakeTool(fit_error=ChildTimeoutError("no event within 50 s", seconds=50.0))
    code, folder = score(tmp_path, tool)
    assert code == 2
    [line] = [json.loads(text) for text in (folder / "fits.jsonl").read_text().splitlines()]
    assert list(line) == list(FIELDS)
    assert line["error"] == "ToolError: cart: no event within 50 s"
    assert line["fit_seconds"] is None
    assert line["log_tail"] == LOG_TEXT.rstrip("\n")
    assert (line["holdout"], line["fill"]) == (CART.holdout_seeds[0], "gap")


def test_score_logs_the_fits_files_lines_and_sha256(tmp_path, bench_cart, caplog):
    caplog.set_level(logging.INFO)
    code, folder = score(tmp_path, FakeTool())
    assert code == 0
    data = (folder / "fits.jsonl").read_bytes()
    lines = data.count(b"\n")
    found = (
        f"fits path={folder / 'fits.jsonl'} lines={lines} sha256={hashlib.sha256(data).hexdigest()}"
    )
    assert found in caplog.messages


def test_a_record_without_a_field_is_refused(tmp_path):
    with (
        FitsFile(tmp_path / "fits.jsonl", power="mains", awake="none") as fits,
        pytest.raises(ValueError, match="lacks"),
    ):
        fits.add({"holdout": 1})


def test_a_bench_arm_without_its_environment_is_refused_before_any_fit(
    tmp_path, bench_cart, caplog
):
    tool = FakeTool()
    cart = bench_method(
        SPEC,
        spawn=tool,
        root=bench_root(tmp_path / "elsewhere", "cart"),
        data_dir=tmp_path / "weights",
        open_url=opener(b"weights bytes"),
    )
    ctx = rescorer(experiment=CART, arms={"none": FAST_ARMS["none"], "cart": cart})
    folder = tmp_path / "run"
    folder.mkdir()
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fits", str(folder / "fits.jsonl")]
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    python = tmp_path / "bench" / "cart" / ".venv" / "bin" / "python"
    assert f"cart: no {python}; run make cart-env" in caplog.text
    assert tool.spawned == []
    assert not (folder / "fits.jsonl").exists()


def test_a_bench_arm_whose_upstream_is_at_another_commit_is_refused(tmp_path, bench_cart, caplog):
    root = bench_root(tmp_path, "cart")
    (root / "cart" / "upstream.lock").write_text(f"https://example.org/a/b {'1' * 40}\n")
    (root / "cart" / "upstream" / ".git").mkdir(parents=True)
    (root / "cart" / "upstream" / ".git" / "HEAD").write_text(f"{'2' * 40}\n")
    tool = FakeTool()
    cart = bench_method(
        SPEC,
        spawn=tool,
        root=root,
        data_dir=tmp_path / "weights",
        open_url=opener(b"weights bytes"),
    )
    ctx = rescorer(experiment=CART, arms={"none": FAST_ARMS["none"], "cart": cart})
    folder = tmp_path / "run"
    folder.mkdir()
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fits", str(folder / "fits.jsonl")]
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert f"is at {'2' * 40}, not {'1' * 40}; run make cart-env" in caplog.text
    assert tool.spawned == []


@pytest.mark.parametrize("flag", ["--fills"])
def test_fits_naming_another_flags_file_is_refused(tmp_path, bench_cart, caplog, flag):
    folder = tmp_path / "run"
    folder.mkdir()
    path = str(folder / "same.jsonl")
    ctx = rescorer(experiment=CART, arms={"none": FAST_ARMS["none"], "cart": FAST_ARMS["cart"]})
    argv = ["score", "--data-dir", str(tmp_path / "data"), "--fits", path, flag, path]
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert "--fits names a file another flag names" in caplog.text


class FakeCaffeinate:
    """Stands in for `subprocess.Popen` in `held_awake`: records its argv and how it ended."""

    def __init__(self, argv: list[str], **kwargs: object) -> None:
        self.argv = list(argv)
        self.events: list[str] = []
        STARTED.append(self)

    def terminate(self) -> None:
        self.events.append("terminate")

    def wait(self) -> int:
        self.events.append("wait")
        return 0


STARTED: list[FakeCaffeinate] = []
"""Each `FakeCaffeinate` started, in order."""


def test_held_awake_on_macos_holds_caffeinate_on_this_pid_and_ends_it(monkeypatch):
    STARTED.clear()
    monkeypatch.setattr(fit_log.subprocess, "Popen", FakeCaffeinate)
    with fit_log.held_awake("darwin") as awake:
        argv = [*fit_log.AWAKE, "-w", str(os.getpid())]
        assert awake == " ".join(argv)
        [process] = STARTED
        assert process.argv == argv
        assert process.events == []
    assert process.events == ["terminate", "wait"]


def test_held_awake_that_cannot_start_caffeinate_is_refused(monkeypatch):
    def refusing(argv: list[str], **kwargs: object) -> None:
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(fit_log.subprocess, "Popen", refusing)
    with (
        pytest.raises(EvaluationError, match="cannot hold the machine awake with caffeinate"),
        fit_log.held_awake("darwin"),
    ):
        pass


def test_held_awake_elsewhere_holds_nothing():
    with fit_log.held_awake("linux") as awake:
        assert awake == "none"
