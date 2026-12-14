"""The parent-child contract end to end: a fake `fit.py` on `bench/common/` through the real runner.

`bko.baselines.bench` starts the script through `bko.core.child.Session`, as a real fill does;
the script reads its command line with `bench/common/fit_script.py`'s parser, its threads and
parameters from `parameters.json`, and serves draws through `bench/common/session.py`. A change
to the argv, the files or the event stream on either side breaks this test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from bko.baselines.bench import BenchSpec, bench_method
from bko.baselines.errors import ToolError
from tests._bench_fixtures import REQUEST, TRAIN, fits
from tests._corpus import REPO_ROOT


SCRIPT = """
import csv, importlib, json, sys
from pathlib import Path

sys.path.insert(0, {common!r})
fit_script = importlib.import_module("fit_script")
session = importlib.import_module("session")
args = fit_script.parser(None).parse_args()
if args.probe:
    sys.exit(1)
given = json.loads(Path(args.parameters).read_text(encoding="utf-8"))
with open(args.train, newline="", encoding="utf-8") as handle:
    header, *body = list(csv.reader(handle))
state = {{"next": 0}}


def fit():
    print("fitting the fake")


def draw(n, out):
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for i in range(n):
            writer.writerow(body[(state["next"] + i) % len(body)])
    state["next"] += n


parameters = json.dumps(given["parameters"], sort_keys=True)
fit_script.write_provenance(
    Path(args.provenance),
    device=args.device,
    implementation=f"fake threads={{given['threads']}} parameters={{parameters}}",
    packages=(),
)
sys.exit(session.serve(fit, draw))
"""
"""A tool that answers each draw with the next training rows, on the shared modules."""

SPEC = BenchSpec(
    "fake",
    "cpu",
    fit_timeout=60.0,
    draw_timeout=60.0,
    batch=40,
    limit=400,
    threads=2,
    parameters=(("depth", 3),),
)


def tool_root(tmp_path: Path, script: str, tool: str = "fake") -> Path:
    """A `bench/` root whose `<tool>/` holds `script` as `fit.py` and this Python as `.venv`."""
    root = tmp_path / "bench"
    (root / tool / ".venv" / "bin").mkdir(parents=True)
    (root / tool / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (root / tool / "requirements.txt").write_text("", encoding="utf-8")
    (root / tool / "fit.py").write_text(script, encoding="utf-8")
    return root


def shared_script() -> str:
    """`SCRIPT` on the checkout's `bench/common/`."""
    return SCRIPT.format(common=str(REPO_ROOT / "bench" / "common"))


def test_a_fake_script_on_the_shared_modules_fills_through_the_real_session(tmp_path):
    root = tool_root(tmp_path, shared_script())
    with fits() as found:
        baseline = bench_method(SPEC, root=root)(TRAIN, REQUEST)
    assert len(baseline.added) == REQUEST.rows
    [record] = found
    assert record["implementation"] == 'fake threads=2 parameters={"depth": 3}'
    assert record["error"] is None
    assert record["device"] == "cpu"
    assert "fitting the fake" in str(record["log_tail"])
    assert float(str(record["fit_seconds"])) >= 0


def test_a_script_that_dies_before_ready_is_a_tool_error_with_its_log(tmp_path):
    root = tool_root(tmp_path, "import sys\nsys.stderr.write('no such model\\n')\nsys.exit(7)\n")
    with fits() as found, pytest.raises(ToolError, match="exit status 7"):
        bench_method(SPEC, root=root)(TRAIN, REQUEST)
    [record] = found
    assert "no such model" in str(record["log_tail"])
    assert str(record["error"]).startswith("ToolError: fake: the event stream ended")
