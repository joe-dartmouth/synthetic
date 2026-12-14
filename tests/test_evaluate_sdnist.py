"""`sdnist`: one holdout's replica fill written as an excerpt and scored through a runner.

The gate never imports SDNist or runs its script: `bench/sdnist/score.py` is read by `ast`, a fake
runner stands in for it, and its real test runs under `make sdnist-test` (ADR
`research/crc-acs-comparison`).
"""

from __future__ import annotations

import ast
import csv
import dataclasses
import hashlib
import io
import json
import logging
import subprocess
import types
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

import bko.core.child as child_module
import bko.evaluate.sdnist_reading as reading
from bko.datasets.crc import ROOT, excerpt_records
from bko.datasets.errors import UnavailableError
from bko.datasets.fetch import read_verified
from bko.evaluate import bench_runner
from bko.evaluate.__main__ import main
from bko.evaluate.arguments import parser
from bko.evaluate.bench_runner import TIMEOUT_SECONDS, ScriptTimeoutError
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.runs_published import P4
from bko.evaluate.sdnist_reading import run_script, run_sdnist
from bko.evaluate.syntheval_inputs import SynthevalFill
from bko.ontology.catalog import CATALOG
from tests._datasets_fixtures import pin
from tests._ontology_fixtures import RoutingOpener
from tests.test_datasets_crc import FIXTURE, MEMBER, bundle, pins
from tests.test_evaluate_bench_runner import FakePopen, HangingPopen


SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "sdnist" / "score.py"


def test_the_sdnist_script_parses_under_python_311():
    ast.parse(SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 11))


def test_the_sdnist_script_imports_no_bko():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    modules |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "subprocess" in modules, "the scan found no import of the script's runner"
    assert not any(module == "bko" or module.startswith("bko.") for module in modules), modules


# The reading: one holdout's replica fill written back as an excerpt and scored through a fake
# runner, over a fixture bundle served under fixture pins. The run folder and store are stood in
# for, since `syntheval`'s tests prove `fills` and `bind` on a real store.

ARCHIVE = bundle({MEMBER: FIXTURE.encode(), f"{ROOT}/config.json": b"{}"})
PIN = pin(ARCHIVE, "crc-excerpts-2-3-0")
PINS = pins(FIXTURE.encode())
LINES = FIXTURE.split("\r\n")
"""The fixture excerpt's header, its four records and the empty text after the last CRLF."""

CANNED = {"k_marginal.k_marginal_synopsys.k_marginal_score": 812.5, "pmse_score": 0.125}
"""What the fake script writes: two of the report's numeric leaves."""


def _load(data_dir: Path, *, sources) -> pd.DataFrame:
    """The fixture excerpt's text records from the verified fixture bundle."""
    return excerpt_records(read_verified(sources[0], data_dir), "crc-ma", PINS)


def _context(opener: RoutingOpener | None = None) -> Context:
    entry = dataclasses.replace(CATALOG["crc-ma"], sources=(PIN,), load=_load)
    return Context(
        open_url=RoutingOpener({PIN.url: ARCHIVE}) if opener is None else opener,
        catalog={"crc-ma": entry},
        dataset=Dataset.CRC_MA,
        experiment=P4["p4-ma"],
    )


class FakeRunner:
    """Stands in for `bench/sdnist/score.py`: records each argv and data file, writes `written`."""

    def __init__(
        self,
        *,
        code: int = 0,
        stdout: str = "",
        stderr: str = "",
        written: str | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.data: list[bytes] = []
        self.roots: list[list[str]] = []
        self.code, self.stdout, self.stderr = code, stdout, stderr
        self.written = json.dumps(CANNED) if written is None else written

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        self.data.append(Path(_flag(argv, "--data")).read_bytes())
        root = Path(_flag(argv, "--data-root"))
        self.roots.append(sorted(str(p.relative_to(root)) for p in root.rglob("*")))
        if self.code == 0 and self.written:
            Path(_flag(argv, "--out")).write_text(self.written, encoding="utf-8")
        return subprocess.CompletedProcess(list(argv), self.code, self.stdout, self.stderr)


def _flag(argv: Sequence[str], name: str) -> str:
    return argv[argv.index(name) + 1]


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A `bench/sdnist/` whose environment holds an interpreter and SDNist's metadata."""
    found = tmp_path / "bench"
    python = found / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    (found / ".venv" / "pyvenv.cfg").write_text("version_info = 3.11.9\n", encoding="utf-8")
    info = found / ".venv" / "lib" / "python3.11" / "site-packages" / "sdnist-2.3.0.dist-info"
    info.mkdir(parents=True)
    monkeypatch.setattr(reading, "bench_dir", lambda: found)
    return found


@dataclasses.dataclass(frozen=True)
class _Store:
    sha256: str


@pytest.fixture
def stored(monkeypatch):
    """Stand in for the folder, the store and their binding: holdout 0's replica fill is the
    excerpt's first two records, holdout 1's its last two, beside a decoy arm's fill."""
    seen: dict[str, object] = {}

    def fake_fills(folder, rows, data, experiment):
        seen["experiment"] = experiment
        records = data.records
        for holdout, part in ((0, records.iloc[:2]), (1, records.iloc[2:])):
            real, test = records, records.iloc[:0]
            yield SynthevalFill(holdout, "decoy-replica", real, test, records.iloc[:1])
            yield SynthevalFill(holdout, "bko-direct-replica", real, test, part)

    monkeypatch.setattr(reading, "EXCERPTS", PINS)
    monkeypatch.setattr(reading, "read_folder", lambda path: types.SimpleNamespace(path=path))
    monkeypatch.setattr(reading, "read_rows", lambda path: _Store("ab" * 32))
    monkeypatch.setattr(reading, "bind", lambda *args, **kwargs: seen.setdefault("bound", True))
    monkeypatch.setattr(reading, "fills", fake_fills)
    return seen


def _args(tmp_path: Path, holdout: int = 1):
    argv = ["sdnist", "p4-ma", "--folder", str(tmp_path / "run"), "--rows", str(tmp_path / "r")]
    argv += ["--holdout", str(holdout), "--data-dir", str(tmp_path / "data")]
    return parser(None).parse_args(argv)


def test_the_named_holdouts_replica_is_written_and_scored(tmp_path, bench, stored, caplog):
    runner = FakeRunner()
    caplog.set_level(logging.INFO)
    text = run_sdnist(_args(tmp_path), _context(), runner=runner)
    assert stored["bound"] is True
    assert stored["experiment"] == P4["p4-ma"]
    [call] = runner.calls
    assert call[:2] == [str(bench / ".venv/bin/python"), str(bench / "score.py")]
    assert _flag(call, "--target") == "MA"
    assert runner.data == ["\r\n".join([LINES[0], LINES[3], LINES[4], ""]).encode()]
    assert f"{MEMBER.removeprefix(ROOT + '/')}" in runner.roots[0]
    assert "config.json" in runner.roots[0]
    table = list(csv.reader(io.StringIO(text)))
    assert table == [
        ["holdout", "arm", "metric", "value"],
        *(["1", "bko-direct-replica", name, repr(value)] for name, value in CANNED.items()),
    ]
    lines = caplog.messages
    assert "sdnist python=3.11.9 version=2.3.0" in lines
    assert f"sdnist store={tmp_path / 'r'} sha256={'ab' * 32}" in lines
    start = lines.index("sdnist start holdout=1 arm=bko-direct-replica")
    sha = hashlib.sha256(runner.data[0]).hexdigest()
    assert lines[start + 1] == f"sdnist file holdout=1 arm=bko-direct-replica rows=2 sha256={sha}"
    assert "sdnist holdout=1 arm=bko-direct-replica metrics=2" in lines


def test_the_written_file_is_the_excerpts_shape(tmp_path, bench, stored, monkeypatch):
    def whole(folder, rows, data, experiment):
        empty = data.records.iloc[:0]
        yield SynthevalFill(0, "bko-direct-replica", data.records, empty, data.records)

    monkeypatch.setattr(reading, "fills", whole)
    runner = FakeRunner()
    run_sdnist(_args(tmp_path, holdout=0), _context(), runner=runner)
    assert runner.data == [FIXTURE.encode()]


def test_a_holdout_the_run_does_not_hold_is_refused(tmp_path, bench, stored):
    with pytest.raises(IdentityError, match="holdout 7") as raised:
        run_sdnist(_args(tmp_path, holdout=7), _context(), runner=FakeRunner())
    assert raised.value.exit_code == 3


def test_a_missing_environment_is_named_before_any_read(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(reading, "bench_dir", lambda: tmp_path / "bench")

    def refusing(path):
        msg = f"read {path} before the environment check"
        raise AssertionError(msg)

    monkeypatch.setattr(reading, "read_folder", refusing)
    monkeypatch.setattr(reading, "read_rows", refusing)
    opener = RoutingOpener({})
    with pytest.raises(UnavailableError, match="make sdnist-env"):
        run_sdnist(_args(tmp_path), _context(opener), runner=FakeRunner())
    assert opener.calls == []
    caplog.set_level(logging.ERROR)
    argv = ["sdnist", "p4-ma", "--folder", str(tmp_path / "run"), "--rows", str(tmp_path / "r")]
    assert main([*argv, "--holdout", "0"], context=_context(opener), out=io.StringIO()) == 2
    assert "make sdnist-env" in caplog.text


def test_a_failing_script_is_reported_with_its_tail(tmp_path, bench, stored):
    stderr = "".join(f"line {n}\n" for n in range(30)) + "ValueError: no target\n"
    stdout = "".join(f"out {n}\n" for n in range(30)) + "report failed\n"
    runner = FakeRunner(code=1, stdout=stdout, stderr=stderr)
    with pytest.raises(EvaluationError, match="ValueError: no target") as raised:
        run_sdnist(_args(tmp_path), _context(), runner=runner)
    assert raised.value.exit_code == 2
    message = str(raised.value)
    assert "line 10\n" not in message
    assert "line 11\n" in message
    assert "out 10\n" not in message
    assert "out 11\n" in message
    assert "report failed" in message


@pytest.mark.parametrize(
    "written",
    [
        "[]",
        '{"a": "high"}',
        '{"a": true}',
        "{",
        "{}",
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1' + "0" * 400 + "}",
    ],
    ids=["array", "text", "bool", "broken", "empty", "nan", "inf", "-inf", "overflow"],
)
def test_metrics_that_are_not_names_to_numbers_are_refused(tmp_path, bench, stored, written):
    with pytest.raises(EvaluationError, match="metrics"):
        run_sdnist(_args(tmp_path), _context(), runner=FakeRunner(written=written))


def test_the_csv_and_the_closing_line_agree(tmp_path, bench, stored, caplog):
    caplog.set_level(logging.INFO)
    text = run_sdnist(_args(tmp_path), _context(), runner=FakeRunner())
    sha = hashlib.sha256(text.encode()).hexdigest()
    assert caplog.messages[-1] == f"sdnist rows={len(CANNED)} sha256={sha}"
    assert len(list(csv.reader(io.StringIO(text)))) == len(CANNED) + 1


def test_the_script_runs_under_the_shared_runner_as_sdnist(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(bench_runner.subprocess, "Popen", HangingPopen)
    monkeypatch.setattr(child_module.os, "killpg", lambda *args: None)
    with pytest.raises(EvaluationError, match="the SDNist script ran longer than") as raised:
        run_script(["python"])
    assert raised.value.exit_code == 2
    assert "ANTHROPIC_API_KEY" not in FakePopen.seen["env"]
    assert FakePopen.seen["timeouts"][0] == TIMEOUT_SECONDS


def test_a_timeout_names_the_fill_and_the_output_so_far(tmp_path, bench, stored):
    def runner(argv):
        raise ScriptTimeoutError("SDNist", TIMEOUT_SECONDS, "computing k-marginal\n", "")

    with pytest.raises(EvaluationError, match="bko-direct-replica/1") as raised:
        run_sdnist(_args(tmp_path), _context(), runner=runner)
    assert "computing k-marginal" in str(raised.value)


def test_an_exit_0_without_the_output_file_is_refused(tmp_path, bench, stored):
    with pytest.raises(EvaluationError, match="no readable metrics"):
        run_sdnist(_args(tmp_path), _context(), runner=FakeRunner(written=""))


def test_a_run_over_no_crc_excerpt_is_refused(tmp_path, bench, stored):
    context = dataclasses.replace(_context(), dataset=Dataset.UCI)
    with pytest.raises(EvaluationError, match="sdnist reads a CRC excerpt's run; p4-ma reads uci"):
        run_sdnist(_args(tmp_path), context, runner=FakeRunner())


def test_versions_the_environment_does_not_state_are_unknown(tmp_path):
    venv = tmp_path / ".venv"
    venv.mkdir()
    assert reading.environment_versions(venv) == ("unknown", "unknown")
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    site = venv / "lib" / "python3.11" / "site-packages"
    for version in ("2.3.0", "2.4.0"):
        (site / f"sdnist-{version}.dist-info").mkdir(parents=True)
    assert reading.environment_versions(venv) == ("unknown", "unknown")


def test_main_writes_the_csv_through_the_real_runner(tmp_path, bench, stored, monkeypatch):
    """The bench's `python` is a shell script that writes `CANNED` to its `--out`."""
    python = bench / ".venv" / "bin" / "python"
    canned = json.dumps(CANNED)
    python.write_text(
        "#!/bin/sh\n"
        "while [ $# -gt 0 ]; do\n"
        f'  if [ "$1" = --out ]; then printf %s \'{canned}\' > "$2"; fi\n'
        "  shift\n"
        "done\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    out = io.StringIO()
    argv = ["sdnist", "p4-ma", "--folder", str(tmp_path / "run"), "--rows", str(tmp_path / "r")]
    argv += ["--holdout", "1", "--data-dir", str(tmp_path / "data")]
    assert main(argv, context=_context(), out=out) == 0
    assert list(csv.reader(io.StringIO(out.getvalue()))) == [
        ["holdout", "arm", "metric", "value"],
        *(["1", "bko-direct-replica", name, repr(value)] for name, value in CANNED.items()),
    ]


def test_the_script_argv_passes_exactly_the_scripts_flags():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    flags = sorted(
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    )
    argv = reading.score_argv(
        python=Path("p"),
        script=Path("s"),
        data=Path("d"),
        target="MA",
        root=Path("r"),
        out=Path("o"),
    )
    assert sorted(item for item in argv if item.startswith("--")) == flags
