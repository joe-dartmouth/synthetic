"""`bko.baselines.bench_files` and the runner's own refusals: what a child writes, checked.

Each check refuses a broken event, drawn file or provenance file with a `ToolError` that names it,
and a spec, a missing requirements file or a weights URL is read as the contract says (ADR
`tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from bko.baselines.bench import BenchSpec, bench_method
from bko.baselines.bench_files import (
    CHILD_FIELDS,
    checked_event,
    drawn_rows,
    environment_problem,
    log_summary,
    provenance,
)
from bko.baselines.bench_given import schema
from bko.baselines.errors import ToolError
from bko.datasets.uci import UCI_FRAME
from tests._bench_fixtures import (
    REQUEST,
    SPEC,
    TRAIN,
    FakeTool,
    fits,
    opener,
    runner,
    weights,
)


GOOD = {**dict.fromkeys(CHILD_FIELDS), "device": "cpu", "implementation": "fake 1.0"}


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (None, "provenance file provenance.json unread"),
        ("not json", "provenance file provenance.json unread"),
        ("[]", "is not a JSON object"),
        (json.dumps({"device": "cpu"}), "lacks"),
        (json.dumps({**GOOD, "device": "cuda"}), "names device 'cuda', not 'cpu'"),
    ],
    ids=["absent", "unreadable", "not-object", "missing-fields", "device"],
)
def test_a_provenance_file_that_breaks_the_contract_is_refused(tmp_path, text, problem):
    path = tmp_path / "provenance.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ToolError, match=f"fake: .*{problem}"):
        provenance(path, "cpu", "fake")


def test_a_provenance_file_gives_only_its_child_fields(tmp_path):
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps({**GOOD, "extra": 1}), encoding="utf-8")
    assert provenance(path, "cpu", "fake") == GOOD


def drawn(tmp_path: Path, text: str, rows: int | None = None) -> tuple[Path, dict[str, object]]:
    """A drawn file holding `text` and its event, whose row count is `rows` or the file's."""
    out = tmp_path / "draw-0.csv"
    out.write_text(text, encoding="utf-8")
    count = max(0, len(text.splitlines()) - 1) if rows is None else rows
    sha256 = hashlib.sha256(text.encode()).hexdigest()
    return out, {"event": "drawn", "rows": count, "sha256": sha256}


def good_rows(n: int) -> str:
    """`n` training rows in the frame's columns, as CSV."""
    return TRAIN.loc[:, list(UCI_FRAME.columns)].head(n).to_csv(index=False)


def test_a_drawn_file_that_was_never_written_is_refused(tmp_path):
    event = {"event": "drawn", "rows": 0, "sha256": "0" * 64}
    with pytest.raises(ToolError, match=r"drawn file .* unread"):
        drawn_rows(tmp_path / "absent.csv", event, 1, UCI_FRAME, "fake")


def test_a_drawn_file_that_is_not_a_csv_is_refused(tmp_path):
    out, event = drawn(tmp_path, 'a,"b\n1,2\n', rows=1)
    with pytest.raises(ToolError, match="is not a CSV"):
        drawn_rows(out, event, 5, UCI_FRAME, "fake")


def test_a_drawn_files_row_count_must_be_its_events(tmp_path):
    out, event = drawn(tmp_path, good_rows(3), rows=2)
    with pytest.raises(ToolError, match="holds 3 rows; its event says 2"):
        drawn_rows(out, event, 5, UCI_FRAME, "fake")


def test_a_drawn_files_columns_must_be_the_frames(tmp_path):
    text = TRAIN.loc[:, list(reversed(UCI_FRAME.columns))].head(2).to_csv(index=False)
    out, event = drawn(tmp_path, text)
    with pytest.raises(ToolError, match="columns are"):
        drawn_rows(out, event, 5, UCI_FRAME, "fake")


def test_an_empty_drawn_file_of_an_empty_draw_needs_the_frames_columns(tmp_path):
    out, event = drawn(tmp_path, "")
    with pytest.raises(ToolError, match="columns are \\[\\]"):
        drawn_rows(out, event, 0, UCI_FRAME, "fake")
    out, event = drawn(tmp_path, ",".join(UCI_FRAME.columns) + "\n")
    assert drawn_rows(out, event, 0, UCI_FRAME, "fake").empty


@pytest.mark.parametrize(
    "event",
    [
        {"event": "drawn", "rows": 1},
        {"event": "ready", "fit_seconds": -1.0},
        {"event": "ready", "fit_seconds": math.nan},
        {"event": "ready", "fit_seconds": math.inf},
        {"event": "ready", "fit_seconds": True},
        {"event": "ready", "fit_seconds": "2"},
        {"event": "ready"},
    ],
    ids=["wrong-kind", "negative", "nan", "inf", "bool", "string", "absent"],
)
def test_a_ready_event_needs_its_kind_and_valid_fit_seconds(event):
    with pytest.raises(ToolError, match="fake: "):
        checked_event(event, "ready", "fake")


@pytest.mark.parametrize("seconds", [0, 0.0, 12, 3.5])
def test_a_ready_event_with_valid_fit_seconds_passes(seconds):
    event = {"event": "ready", "fit_seconds": seconds}
    assert checked_event(event, "ready", "fake") == event


def test_a_missing_requirements_file_names_its_make_target(tmp_path):
    root = tmp_path / "bench"
    (root / "fake").mkdir(parents=True)
    (root / "fake" / "fit.py").write_text("", encoding="utf-8")
    tool = FakeTool()
    with (
        fits() as found,
        pytest.raises(ToolError, match=r"requirements\.txt unread.*make fake-env"),
    ):
        bench_method(SPEC, spawn=tool, root=root)(TRAIN, REQUEST)
    assert tool.spawned == []
    assert found == []


def test_a_weights_url_without_a_revision_records_none(tmp_path):
    source = weights()
    plain = type(source)(
        name=source.name,
        url="https://example.org/model.bin",
        filename=source.filename,
        size=source.size,
        sha256=source.sha256,
        agreement=None,
    )
    spec = BenchSpec(
        "fake", "cpu", fit_timeout=5.0, draw_timeout=5.0, batch=40, limit=400, weights=(plain,)
    )
    with fits() as found:
        runner(
            tmp_path, FakeTool(), spec, data_dir=tmp_path / "d", open_url=opener(b"weights bytes")
        )(TRAIN, REQUEST)
    [record] = found
    assert record["weights"] == [
        {"source": source.name, "revision": None, "file": "model.bin", "sha256": source.sha256}
    ]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"fit_timeout": 0.0}, "timeouts must be positive"),
        ({"draw_timeout": -1.0}, "timeouts must be positive"),
        ({"batch": 0}, "must be at least 1"),
        ({"threads": 0}, "must be at least 1"),
        ({"limit": 0}, "limit 0 is outside"),
    ],
)
def test_a_spec_refuses_sizes_and_timeouts_no_fill_runs_under(changes, problem):
    fields = {"fit_timeout": 1.0, "draw_timeout": 1.0, "batch": 1, "limit": 1} | changes
    with pytest.raises(ValueError, match=problem):
        BenchSpec("fake", "cpu", **fields)


def test_the_schema_gives_each_columns_kind_codes_or_range():
    found = json.loads(json.dumps(schema(UCI_FRAME)))
    assert (found["frame"], found["label"]) == (UCI_FRAME.name, UCI_FRAME.label)
    assert found["fraction_digits"] == UCI_FRAME.fraction_digits
    columns = {column["name"]: column for column in found["columns"]}
    assert list(columns) == list(UCI_FRAME.columns)
    assert columns[UCI_FRAME.label] == {
        "name": UCI_FRAME.label,
        "kind": "label",
        "codes": list(UCI_FRAME.label_codes),
    }
    assert columns["cp"] == {
        "name": "cp",
        "kind": "categorical",
        "codes": sorted(UCI_FRAME.codebook["cp"]),
    }
    ranges = {r.field: [r.low, r.high] for r in UCI_FRAME.ranges}
    for name in UCI_FRAME.columns:
        if name != UCI_FRAME.label and name not in UCI_FRAME.categorical:
            kind = "fractional" if name in UCI_FRAME.fractional else "whole"
            assert columns[name] == {"name": name, "kind": kind, "range": ranges[name]}


def test_a_log_summary_of_an_absent_log_is_empty(tmp_path):
    assert log_summary(tmp_path / "absent.log") == (0, "")


def test_an_environment_without_an_interpreter_names_its_make_target(tmp_path):
    assert environment_problem(tmp_path / "fake", "fake") == (
        f"fake: no {tmp_path / 'fake' / '.venv' / 'bin' / 'python'}; run make fake-env"
    )
