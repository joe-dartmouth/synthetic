"""`bko.baselines.bench`: a comparator outside the lock, driven through one fit and many draws.

Every test runs a fake child in place of `bench/<tool>/fit.py`: it answers each draw command from
the training rows the runner wrote, so the quota, rejection, shortfall and contract checks run in
the lock as they do for a real tool, and no bench environment is needed.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bko.baselines import bench as bench_module
from bko.baselines.bench import BENCH, FIT_SINK, BenchSpec, ToolError, bench_method
from bko.baselines.bench_given import Given, given_of
from bko.baselines.errors import OutputContractError, ShortfallError
from bko.baselines.methods import augment
from bko.baselines.request import Method, Request, Stratum, stratum_keys
from bko.core.child import ChildError, ChildTimeoutError
from bko.datasets.cells import LABEL
from bko.datasets.sources import Source
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.filling import fill_arm
from tests._baselines_fixtures import EDGE, QUOTA, full_records


TRAIN = full_records()

REQUEST = Request(quota=QUOTA, seed=3, frame=UCI_FRAME)

SPEC = BenchSpec("fake", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400)
"""A CPU tool asked for 40 rows a draw, at most 400 rows a fill."""

CHILD_PROVENANCE: Mapping[str, object] = {
    "implementation": "fake 1.0",
    "freeze_sha256": "f" * 64,
    "gpu": None,
    "driver": None,
    "cuda": None,
    "torch": None,
    "versions": {"python": "3.12.0"},
}
"""What a tool's provenance file holds, less its device, which the fake copies from its argv."""

type Answer = Callable[[pd.DataFrame, int, Given | None], pd.DataFrame]
"""The rows a fake tool writes for a draw: the training rows, the rows asked and the `given`."""


def cycling() -> Answer:
    """Answer each draw with the next training rows in order, wrapping round."""
    offset = [0]

    def answer(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
        picks = [(offset[0] + i) % len(train) for i in range(n)]
        offset[0] += n
        return train.iloc[picks]

    return answer


def matching(train: pd.DataFrame, given: Given) -> pd.Series:
    """Whether each training row meets every condition of `given`."""
    keep = pd.Series(True, index=train.index)
    for column, condition in given.items():
        if "in" in condition:
            keep &= train[column].isin(list(condition["in"]))
        else:
            low, high = condition["range"]
            keep &= train[column].between(low, high)
    return keep


class FakeTool:
    """Stands in for `Session` as the runner's spawn: records each child and what it was told."""

    def __init__(
        self,
        answer: Answer | None = None,
        *,
        fit_error: Exception | None = None,
        draw_error: Exception | None = None,
        wrong_sha256: bool = False,
        probe: int = 0,
    ) -> None:
        self.answer = answer or cycling()
        self.fit_error, self.draw_error = fit_error, draw_error
        self.wrong_sha256, self.probe = wrong_sha256, probe
        self.spawned: list[tuple[list[str], dict[str, str], Path]] = []
        self.commands: list[dict[str, Any]] = []
        self.timeouts: list[float] = []
        self.killed = 0
        self.files: dict[str, str] = {}

    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], log: Path) -> FakeChild:
        self.spawned.append((list(argv), dict(env), log))
        return FakeChild(self, list(argv))


def flag(argv: Sequence[str], name: str) -> str:
    """The value after `name` in `argv`."""
    return argv[list(argv).index(name) + 1]


class FakeChild:
    """One fake child: `ready` once, then a `drawn` event per command, from the training rows."""

    def __init__(self, tool: FakeTool, argv: list[str]) -> None:
        self.tool, self.argv = tool, argv
        self.probing = "--probe" in argv
        self.started = False
        self.pending: list[Mapping[str, object]] = []
        if not self.probing:
            self.train = pd.read_csv(flag(argv, "--train"))
            for name in ("--train", "--schema", "--parameters"):
                tool.files[name] = Path(flag(argv, name)).read_text(encoding="utf-8")

    def event(self, timeout: float) -> Mapping[str, object]:
        self.tool.timeouts.append(timeout)
        if not self.started:
            self.started = True
            if self.tool.fit_error is not None:
                raise self.tool.fit_error
            return {"event": "ready", "fit_seconds": 2.5}
        if self.tool.draw_error is not None:
            raise self.tool.draw_error
        return self.pending.pop(0)

    def send(self, command: Mapping[str, object]) -> None:
        self.tool.commands.append(dict(command))
        given = command.get("given")
        asked = int(str(command["draw"]))
        rows = self.tool.answer(self.train, asked, given if isinstance(given, dict) else None)
        text = rows.to_csv(index=False)
        Path(str(command["out"])).write_text(text, encoding="utf-8")
        sha256 = "0" * 64 if self.tool.wrong_sha256 else hashlib.sha256(text.encode()).hexdigest()
        self.pending.append({"event": "drawn", "rows": len(rows), "sha256": sha256})

    def close(self, timeout: float) -> int:
        if self.probing:
            return self.tool.probe
        provenance = {**CHILD_PROVENANCE, "device": flag(self.argv, "--device")}
        Path(flag(self.argv, "--provenance")).write_text(json.dumps(provenance), encoding="utf-8")
        return 0

    def kill(self) -> None:
        self.tool.killed += 1


def bench_root(tmp_path: Path, tool: str = "fake") -> Path:
    """A `bench/` root holding `<tool>/requirements.txt`, as `make <tool>-env` reads it."""
    root = tmp_path / "bench"
    (root / tool).mkdir(parents=True)
    (root / tool / "requirements.txt").write_text("numpy==2.0.0\n", encoding="utf-8")
    return root


@contextmanager
def fits() -> Generator[list[Mapping[str, object]]]:
    """Collect every record the runner passes to `FIT_SINK` while the body runs."""
    found: list[Mapping[str, object]] = []
    token = FIT_SINK.set(found.append)
    try:
        yield found
    finally:
        FIT_SINK.reset(token)


def runner(tmp_path: Path, tool: FakeTool, spec: BenchSpec = SPEC, **kwargs: Any):
    return bench_method(spec, spawn=tool, root=bench_root(tmp_path, spec.tool), **kwargs)


def test_the_arm_runs_its_script_with_no_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("HOME", "/home/x")
    tool = FakeTool()
    baseline = augment(TRAIN, Method.CTGAN, REQUEST, methods={Method.CTGAN: runner(tmp_path, tool)})
    assert len(baseline.added) == REQUEST.rows
    [(argv, env, log)] = tool.spawned
    work = Path(flag(argv, "--work"))
    script = tmp_path / "bench" / "fake"
    assert argv == [
        str(script / ".venv" / "bin" / "python"),
        str(script / "fit.py"),
        "--train",
        str(work / "train.csv"),
        "--schema",
        str(work / "schema.json"),
        "--seed",
        "3",
        "--device",
        "cpu",
        "--parameters",
        str(work / "parameters.json"),
        "--work",
        str(work),
        "--provenance",
        str(work / "provenance.json"),
    ]
    assert log.parent == work
    assert env == {
        "PATH": "/bin",
        "HOME": "/home/x",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    assert pd.read_csv(io.StringIO(tool.files["--train"])).equals(
        TRAIN.loc[:, list(UCI_FRAME.columns)].reset_index(drop=True)
    )
    schema = json.loads(tool.files["--schema"])
    assert [column["name"] for column in schema["columns"]] == list(UCI_FRAME.columns)
    assert json.loads(tool.files["--parameters"]) == {"threads": 1, "parameters": {}}
    assert not work.exists()


def test_a_fit_past_its_timeout_is_a_tool_error(tmp_path):
    tool = FakeTool(fit_error=ChildTimeoutError("no event within 50 s", seconds=50.0))
    with pytest.raises(ToolError, match="fake: no event within 50 s"):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    assert tool.timeouts == [SPEC.fit_timeout]
    assert tool.killed >= 1
    assert tool.commands == []


def test_a_tool_error_is_not_retried(tmp_path, caplog):
    tool = FakeTool(draw_error=ChildError("the event stream ended, exit status 1"))
    caplog.set_level(logging.INFO)
    with pytest.raises(ToolError, match="exit status 1"):
        fill_arm(
            runner(tmp_path, tool),
            TRAIN,
            REQUEST,
            holdout=4,
            attempts=5,
            name="fake",
            kind="gap",
        )
    assert len(tool.spawned) == 1
    assert [m for m in caplog.messages if m.startswith("tool ")] == [
        "tool holdout=4 arm=fake attempt=1"
    ]
    assert not [m for m in caplog.messages if m.startswith(("retry ", "refused "))]


def one_cell(cell: Stratum) -> Answer:
    """Answer with only the asked rows' training rows of `cell`: fewer rows than asked."""
    inner = cycling()

    def answer(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
        rows = inner(train, n, given)
        keys = stratum_keys(rows, REQUEST.strata, axes=UCI_FRAME.cell_axes)
        return rows.loc[[key == cell for key in keys]]

    return answer


def test_a_short_fill_is_a_shortfall_with_the_partial_rows(tmp_path):
    cell = (f">={EDGE}", "female", 1)
    tool = FakeTool(one_cell(cell))
    with fits() as found, pytest.raises(ShortfallError) as raised:
        runner(tmp_path, tool)(TRAIN, REQUEST)
    error = raised.value
    assert str(error).startswith(f"fake asked for {SPEC.limit} rows and still lacks ")
    assert len(tool.commands) == SPEC.limit // SPEC.batch
    assert dict(error.short) == {f"<{EDGE}/female/1": 3, f">={EDGE}/male/0": 2}
    assert stratum_keys(error.added, REQUEST.strata, axes=UCI_FRAME.cell_axes) == [cell] * 5
    assert error.baseline is not None
    assert error.baseline.params["short"] == dict(error.short)
    [record] = found
    assert record["short"] == dict(error.short)
    assert record["kept_rows"] == 5
    assert record["drawn_rows"] == SPEC.limit


def outside_the_codebook() -> Answer:
    inner = cycling()
    return lambda train, n, given: inner(train, n, given).assign(cp=9)


def missing_a_value() -> Answer:
    inner = cycling()

    def answer(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
        rows = inner(train, n, given).astype({"chol": "float64"})
        return rows.assign(chol=[float("nan"), *rows["chol"].iloc[1:]])

    return answer


def outside_the_axis() -> Answer:
    inner = cycling()
    return lambda train, n, given: inner(train, n, given).assign(sex=5)


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (outside_the_codebook, "cp holds"),
        (outside_the_axis, r"sex holds \[5\]"),
        (missing_a_value, "missing"),
    ],
    ids=["codebook", "axis", "nan"],
)
def test_rows_outside_the_codebook_or_nan_break_the_output_contract(tmp_path, answer, problem):
    tool = FakeTool(answer())
    with pytest.raises(OutputContractError, match=problem):
        augment(TRAIN, Method.CTGAN, REQUEST, methods={Method.CTGAN: runner(tmp_path, tool)})
    assert tool.killed >= 1


def doubling() -> Answer:
    """Twice the rows asked for."""
    inner = cycling()
    return lambda train, n, given: inner(train, 2 * n, given)


def test_a_drawn_file_with_more_rows_than_asked_is_a_tool_error(tmp_path):
    with pytest.raises(ToolError, match="80 rows for a draw of 40"):
        runner(tmp_path, FakeTool(doubling()))(TRAIN, REQUEST)


def halving() -> Answer:
    """Half the rows asked for."""
    inner = cycling()
    return lambda train, n, given: inner(train, n // 2, given)


def test_the_quota_not_the_tools_row_count_decides_what_is_kept(tmp_path):
    tool = FakeTool(halving())
    with fits() as found:
        baseline = augment(
            TRAIN, Method.CTGAN, REQUEST, methods={Method.CTGAN: runner(tmp_path, tool)}
        )
    assert len(baseline.added) == REQUEST.rows
    [record] = found
    assert record["drawn_rows"] == SPEC.batch * len(tool.commands)


def every_other_past_the_range() -> Answer:
    """The training rows in order, every other one with `trestbps` past the split's maximum."""
    inner = cycling()

    def answer(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
        rows = inner(train, n, given).astype({"trestbps": "float64"})
        past = [i % 2 == 0 for i in range(len(rows))]
        rows.loc[past, "trestbps"] = train["trestbps"].max() + 0.6
        return rows

    return answer


def test_a_row_past_the_splits_range_is_rejected_not_kept(tmp_path):
    tool = FakeTool(every_other_past_the_range())
    baseline = augment(TRAIN, Method.CTGAN, REQUEST, methods={Method.CTGAN: runner(tmp_path, tool)})
    assert len(baseline.added) == REQUEST.rows
    assert baseline.added["trestbps"].max() <= TRAIN["trestbps"].max()


def commands(tmp_path: Path, name: str) -> list[dict[str, Any]]:
    tool = FakeTool()
    runner(tmp_path / name, tool)(TRAIN, REQUEST)
    return [{**command, "out": Path(command["out"]).name} for command in tool.commands]


def test_the_same_request_gives_the_same_draw_commands(tmp_path):
    first = commands(tmp_path, "a")
    assert first
    assert first == commands(tmp_path, "b")


def test_a_drawn_file_with_another_sha256_is_a_tool_error(tmp_path):
    tool = FakeTool(wrong_sha256=True)
    with pytest.raises(ToolError, match="does not hash to its drawn event's sha256"):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    assert tool.killed >= 1


def test_a_cuda_arm_is_refused_on_a_host_without_cuda(tmp_path):
    spec = BenchSpec("fake", "cuda", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400)
    tool = FakeTool(probe=1)
    with pytest.raises(ToolError, match="fake: the environment's torch sees no CUDA"):
        runner(tmp_path, tool, spec)(TRAIN, REQUEST)
    [(argv, env, _)] = tool.spawned
    assert argv[-1] == "--probe"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_a_cuda_arm_fits_once_its_probe_sees_cuda(tmp_path):
    spec = BenchSpec("fake", "cuda", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400)
    tool = FakeTool()
    runner(tmp_path, tool, spec)(TRAIN, REQUEST)
    assert [argv[-1] == "--probe" for argv, _, _ in tool.spawned] == [True, False]
    assert flag(tool.spawned[1][0], "--device") == "cuda"


WEIGHTS = b"weights bytes"


def weights(data: bytes = WEIGHTS) -> Source:
    return Source(
        name="fake-weights",
        url="https://example.org/org/model/resolve/0123abcd/model.bin",
        filename="model.bin",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        agreement=None,
    )


def opener(data: bytes) -> Callable[[str, float], io.BytesIO]:
    def open_url(url: str, timeout: float) -> io.BytesIO:
        return io.BytesIO(data)

    return open_url


def test_a_weights_file_with_another_sha256_is_never_passed(tmp_path):
    spec = BenchSpec(
        "fake", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400, weights=(weights(),)
    )
    tool = FakeTool()
    arm = runner(tmp_path, tool, spec, data_dir=tmp_path / "data", open_url=opener(b"other bytes!"))
    with pytest.raises(ToolError, match="fake-weights"):
        arm(TRAIN, REQUEST)
    assert tool.spawned == []


def test_a_present_weights_file_is_passed_with_its_sha256(tmp_path):
    source = weights()
    spec = BenchSpec(
        "fake", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400, weights=(source,)
    )
    data = tmp_path / "data"
    for name in ("first", "second"):
        tool = FakeTool()
        with fits() as found:
            bench_method(
                spec,
                spawn=tool,
                root=bench_root(tmp_path / name),
                data_dir=data,
                open_url=opener(WEIGHTS),
            )(TRAIN, REQUEST)
        [(argv, _, _)] = tool.spawned
        path = Path(flag(argv, "--weights"))
        assert path.read_bytes() == WEIGHTS
        [record] = found
        assert record["weights"] == [
            {
                "source": "fake-weights",
                "revision": "0123abcd",
                "file": "model.bin",
                "sha256": source.sha256,
            }
        ]


def half_outside(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
    """`n` rows: the first half, rounded up, from the stratum `given` names, the rest outside it."""
    assert given is not None
    inside = train.loc[matching(train, given)]
    outside = train.loc[~matching(train, given)]
    half = (n + 1) // 2
    picks = [inside.iloc[i % len(inside)] for i in range(half)]
    picks += [outside.iloc[i % len(outside)] for i in range(n - half)]
    return pd.DataFrame(picks, columns=train.columns)


CONDITIONAL = BenchSpec(
    "fake", "cpu", fit_timeout=50.0, draw_timeout=7.0, batch=40, limit=400, conditional=True
)


def test_a_conditional_arm_asks_each_stratum_and_keeps_only_its_rows(tmp_path):
    tool = FakeTool(half_outside)
    arm = runner(tmp_path, tool, CONDITIONAL)
    baseline = augment(TRAIN, Method.CTGAN, REQUEST, methods={Method.CTGAN: arm})
    keys = stratum_keys(baseline.added, REQUEST.strata, axes=UCI_FRAME.cell_axes)
    assert keys == [stratum for stratum, n in REQUEST.quota.items() for _ in range(n)]
    asked = [(command["draw"], command["given"]) for command in tool.commands]
    expected = []
    for stratum, quota in REQUEST.quota.items():
        given = json.loads(json.dumps(given_of(stratum, REQUEST)))
        need = quota
        while need:
            expected.append((need, given))
            need -= (need + 1) // 2
    assert asked == expected


def test_given_of_reads_coded_banded_and_label_columns():
    assert given_of((f"<{EDGE}", "female", 1), REQUEST) == {
        "age": {"range": [18, EDGE - 1]},
        "sex": {"in": [0]},
        LABEL: {"in": [1]},
    }
    assert given_of((f">={EDGE}", "male", 0), REQUEST) == {
        "age": {"range": [EDGE, 120]},
        "sex": {"in": [1]},
        LABEL: {"in": [0]},
    }


def never_inside(train: pd.DataFrame, n: int, given: Given | None) -> pd.DataFrame:
    assert given is not None
    outside = train.loc[~matching(train, given)]
    return outside.iloc[[i % len(outside) for i in range(n)]]


def test_a_conditional_arm_short_at_its_limit_is_a_shortfall(tmp_path):
    tool = FakeTool(never_inside)
    with pytest.raises(ShortfallError) as raised:
        runner(tmp_path, tool, CONDITIONAL)(TRAIN, REQUEST)
    assert sum(command["draw"] for command in tool.commands) == CONDITIONAL.limit
    assert dict(raised.value.short) == {
        "/".join(map(str, stratum)): n for stratum, n in REQUEST.quota.items()
    }
    assert raised.value.added.empty


def test_a_spec_refuses_a_limit_past_the_synthesizers_ceiling():
    with pytest.raises(ValueError, match="limit"):
        BenchSpec("fake", "cpu", fit_timeout=1.0, draw_timeout=1.0, batch=1, limit=10**9)


def test_each_bench_method_is_its_tools_arm():
    assert all(method.value == spec.tool for method, spec in BENCH.items())
    assert all(method.adds_rows for method in BENCH)
    assert bench_module.FIT_SINK.get() is None
