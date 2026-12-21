"""`bko.baselines.bench`: the record each fit passes to `FIT_SINK`, finished or failed.

A fit that ends in a `ToolError`, a child's timeout or a contract break still passes its record,
with the error, its elapsed seconds and its log's last lines, so a fit that did not finish leaves
the progress its log shows (ADR `tooling/out-of-lock-comparator-arms`, Provenance).
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
from datetime import datetime, timedelta

import pytest

from bko.baselines.bench_files import CHILD_FIELDS
from bko.baselines.errors import OutputContractError, ToolError
from bko.core.child import ChildError, ChildTimeoutError
from tests._bench_fixtures import (
    LOG_TEXT,
    REQUEST,
    SCRIPT,
    SPEC,
    TRAIN,
    FakeTool,
    cycling,
    fits,
    runner,
)


def test_a_finished_fit_records_its_host_script_times_and_log(tmp_path):
    with fits() as found:
        runner(tmp_path, FakeTool())(TRAIN, REQUEST)
    [record] = found
    assert record["platform"] == platform.platform()
    assert record["machine"] == platform.machine()
    assert record["cpu_count"] == os.cpu_count()
    assert record["script_sha256"] == hashlib.sha256(SCRIPT).hexdigest()
    started = datetime.fromisoformat(str(record["started"]))
    ended = datetime.fromisoformat(str(record["ended"]))
    assert started.utcoffset() == timedelta(0)
    assert started <= ended
    assert float(str(record["elapsed_seconds"])) >= 0
    assert record["error"] is None
    assert record["log_bytes"] == len(LOG_TEXT.encode())
    assert record["log_tail"] == LOG_TEXT.rstrip("\n")
    assert record["fit_seconds"] == pytest.approx(2.5)


def test_a_fit_past_its_timeout_records_the_error_and_its_log(tmp_path):
    tool = FakeTool(fit_error=ChildTimeoutError("no event within 50 s", seconds=50.0))
    with fits() as found, pytest.raises(ToolError):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    [record] = found
    assert record["error"] == "ToolError: fake: no event within 50 s"
    assert record["fit_seconds"] is None
    assert all(record[name] is None for name in CHILD_FIELDS)
    assert (record["kept_rows"], record["short"], record["drawn_rows"]) == (None, None, 0)
    assert record["log_tail"] == LOG_TEXT.rstrip("\n")
    assert (record["holdout"], record["fill"], record["seed"]) == (-1, "none", REQUEST.seed)


def test_a_draw_that_fails_after_the_fit_records_the_fit_seconds(tmp_path):
    tool = FakeTool(draw_error=ChildError("the event stream ended, exit status 1"))
    with fits() as found, pytest.raises(ToolError):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    [record] = found
    assert record["fit_seconds"] == pytest.approx(2.5)
    assert record["drawn_rows"] == 0
    assert str(record["error"]).endswith("exit status 1")


def test_a_contract_break_records_the_error(tmp_path):
    inner = cycling()
    tool = FakeTool(lambda train, n, given: inner(train, n, given).assign(cp=9))
    with fits() as found, pytest.raises(OutputContractError):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    [record] = found
    assert str(record["error"]).startswith("OutputContractError: the output breaks its contract")


def test_a_child_that_exits_non_zero_names_its_log(tmp_path):
    with pytest.raises(ToolError, match="its child exited, exit status 3") as raised:
        runner(tmp_path, FakeTool(exit_code=3))(TRAIN, REQUEST)
    assert "step 2 of 2" in str(raised.value)


def test_a_fit_logs_its_start_its_ready_each_draw_and_its_exit(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="bko.baselines.bench")
    tool = FakeTool()
    runner(tmp_path, tool)(TRAIN, REQUEST)
    lines = [r.getMessage() for r in caplog.records if r.name == "bko.baselines.bench"]
    assert lines[0] == (
        "bench fit holdout=-1 fill=none tool=fake seed=3 device=cpu threads=1 fit_timeout=50"
        " draw_timeout=7"
    )
    assert lines[1] == "bench ready holdout=-1 fill=none tool=fake fit_seconds=2.5"
    draws = [line for line in lines if line.startswith("bench draw ")]
    assert len(draws) == len(tool.commands)
    assert draws[0].startswith(f"bench draw holdout=-1 fill=none tool=fake asked={SPEC.batch} ")
    assert lines[-1].startswith("bench exit holdout=-1 fill=none tool=fake status=0 elapsed=")


@pytest.mark.parametrize(("dropped", "shown"), [(None, "none"), (2, "2")])
def test_each_draw_logs_the_rows_its_tool_dropped(tmp_path, caplog, dropped, shown):
    caplog.set_level(logging.INFO, logger="bko.baselines.bench")
    runner(tmp_path, FakeTool(dropped=dropped))(TRAIN, REQUEST)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("bench draw ")]
    assert lines
    assert all(f" dropped={shown} seconds=" in line for line in lines)


@pytest.mark.parametrize("dropped", [-1, SPEC.batch + 1, True, "2", 1.0])
def test_a_drawn_event_whose_dropped_is_not_a_count_within_the_draw_is_a_tool_error(
    tmp_path, dropped
):
    with pytest.raises(ToolError, match=f"its drawn event's dropped is {dropped!r} for a draw"):
        runner(tmp_path, FakeTool(dropped=dropped))(TRAIN, REQUEST)


@pytest.mark.parametrize(("dropped", "total"), [(None, None), (0, 0), (2, 2)])
def test_the_record_totals_the_rows_each_draw_dropped(tmp_path, dropped, total):
    tool = FakeTool(dropped=dropped)
    with fits() as found:
        runner(tmp_path, tool)(TRAIN, REQUEST)
    [record] = found
    assert record["dropped_rows"] == (None if total is None else total * len(tool.commands))


def test_the_record_carries_the_specs_parameters_and_the_tools_settings(tmp_path):
    with fits() as found:
        runner(tmp_path, FakeTool())(TRAIN, REQUEST)
    [record] = found
    assert record["parameters"] == dict(SPEC.parameters)
    assert record["settings"] == {}


def test_a_failed_fit_logs_its_error_and_elapsed_seconds(tmp_path, caplog):
    tool = FakeTool(fit_error=ChildTimeoutError("no event within 50 s", seconds=50.0))
    with pytest.raises(ToolError):
        runner(tmp_path, tool)(TRAIN, REQUEST)
    [line] = [r for r in caplog.records if r.getMessage().startswith("bench failed ")]
    assert line.levelno == logging.WARNING
    assert "error=ToolError: fake: no event within 50 s" in line.getMessage()
    assert " elapsed=" in line.getMessage()
