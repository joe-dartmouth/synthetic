"""`panel --reuse`'s source: an earlier reading `bko.evaluate.reuse.opened` refuses or reads."""

from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path

import pytest

from bko.evaluate.data import Dataset, load
from bko.evaluate.errors import IdentityError
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.reuse_source import opened
from tests.test_evaluate_panel import FAST_PANEL
from tests.test_evaluate_reuse import (
    ARMS,
    REUSING,
    context,
    flags,
    read,
    source_reading,
    stored_again,
)


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def edited(path: Path, edit) -> None:
    """Rewrite the text file at `path` through `edit`."""
    path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")


def dropped(prefix: str):
    """An edit that drops each log line whose message starts with `prefix`."""
    return lambda text: "".join(
        line for line in text.splitlines(keepends=True) if f": {prefix}" not in line
    )


def replaced(pattern: str, value: str):
    """An edit that replaces `pattern`'s first group in each log line with `value`."""
    return lambda text: re.sub(pattern, lambda m: m[0].replace(m[1], value), text)


REFUSALS = {
    "no done line": (
        "scores.log",
        dropped("panel done "),
        r"does not end panel done holdouts=2; its last message is 'scores rows=",
    ),
    "done short": (
        "scores.log",
        replaced(r"panel done holdouts=(\d+)", "1"),
        r"does not end panel done holdouts=2; its last message is 'panel done holdouts=1'",
    ),
    "no reading line": ("scores.log", dropped("panel reading "), r"0 distinct panel reading"),
    "dirty tree": (
        "scores.log",
        replaced(r"versions commit=\S+ dirty=(\S+)", "true"),
        r"versions lines read dirty=\['true'\], not a clean tree",
    ),
    "store sha256": (
        "scores.log",
        replaced(r"panel rows=\S+ sha256=(\w+)", "0" * 64),
        r"rows\.jsonl's sha256 \w+ is not \S+ panel rows line's 0{64}",
    ),
    "folder log sha256": (
        "folder",
        lambda text: text + text.splitlines(keepends=True)[-1],
        r"log and candidates sha256s .* are not ",
    ),
    "scores sha256": (
        "scores.csv",
        lambda text: text.replace("\n", "\r\n", 1),
        r"scores\.csv's sha256 is not \S+ scores line's \w+",
    ),
    "no experiment line": ("scores.log", dropped("experiment run="), r"0 distinct experiment"),
    "no versions line": ("scores.log", dropped("versions "), r"versions lines read dirty=\[\]"),
    "no panel rows line": ("scores.log", dropped("panel rows="), r"0 distinct panel rows"),
    "no shared folder line": (
        "scores.log",
        dropped("shared folder="),
        r"0 distinct shared folder role=folder",
    ),
    "no scores line": ("scores.log", dropped("scores rows="), r"0 distinct scores lines"),
    "two reading lines": (
        "scores.log",
        lambda text: re.sub(
            r"^(.*: panel reading .*settings=)(\S+)$",
            lambda m: f"{m[0]}\n{m[1]}lr:{'0' * 12}",
            text,
            flags=re.MULTILINE,
        ),
        r"2 distinct panel reading lines, not 1 \(pattern ",
    ),
    "malformed settings": (
        "scores.log",
        replaced(r"panel reading .* settings=(\S+)", "lr:zz"),
        r"holds the settings item 'lr:zz', not <model>:<12 hex digits> or <model>:unstable",
    ),
    "versions not JSON": (
        "scores.log",
        replaced(r"versions commit=\S+ dirty=false (.*)", "{"),
        r"versions line holds '\{', not JSON",
    ),
    "conflicting split lines": (
        "scores.log",
        lambda text: re.sub(
            r"^(.*: split seed=0 .*)$", r"\1\n\1 extra", text, count=1, flags=re.MULTILINE
        ),
        r"logs two different lines for 0",
    ),
    **{
        f"folder named {name!r}": (
            "scores.log",
            replaced(r"shared folder=(.+) role=folder", name),
            r"whose name is not a folder directly under",
        )
        for name in ("..", "/", ".", "/elsewhere/..")
    },
}


@pytest.mark.parametrize("refusal", list(REFUSALS))
def test_a_source_is_refused(tmp_path, caplog, refusal):
    panel, store = source_reading(tmp_path, caplog)
    data = load(Dataset.UCI, tmp_path / "data", context(tmp_path, REUSING, ARMS, FAST_PANEL))
    runs = {DEFAULT_RUN: NamedRun(REUSING)}
    assert opened(panel, store, root=tmp_path, data=data, runs=runs).run == DEFAULT_RUN
    where, edit, message = REFUSALS[refusal]
    target = stored_again(tmp_path, panel)[0] / "scores.log" if where == "folder" else panel / where
    edited(target, edit)
    with pytest.raises(IdentityError, match=message):
        opened(panel, store, root=tmp_path, data=data, runs=runs)


def test_a_refused_source_stops_the_reading_before_any_holdout(tmp_path, caplog):
    panel, source_store = source_reading(tmp_path, caplog)
    edited(panel / "scores.log", dropped("panel done "))
    caplog.set_level(logging.INFO)
    sink = tmp_path / "reused.csv"
    folder, store = stored_again(tmp_path, panel)
    assert read(tmp_path, folder, store, flags=flags(panel, source_store, sink)) == (3, "")
    assert not [m for m in caplog.messages if m.startswith("split seed=")]
    assert not sink.exists()


def test_a_source_of_other_records_is_refused_by_its_stores_binding(tmp_path, caplog):
    panel, store = source_reading(tmp_path, caplog)
    data = load(Dataset.UCI, tmp_path / "data", context(tmp_path, REUSING, ARMS, FAST_PANEL))
    other = dataclasses.replace(data, records=data.records.iloc[1:])
    assert other.digest != data.digest
    runs = {DEFAULT_RUN: NamedRun(REUSING)}
    with pytest.raises(IdentityError, match=rf"the store names the data '{data.digest}', not"):
        opened(panel, store, root=tmp_path, data=other, runs=runs)


def test_a_source_of_an_unregistered_run_is_refused(tmp_path, caplog):
    panel, store = source_reading(tmp_path, caplog)
    data = load(Dataset.UCI, tmp_path / "data", context(tmp_path, REUSING, ARMS, FAST_PANEL))
    with pytest.raises(IdentityError, match=r"reads the run 'e1', which is not a registered run"):
        opened(panel, store, root=tmp_path, data=data, runs={"other": NamedRun(REUSING)})


def test_the_source_folder_is_read_under_runs_dir(tmp_path, caplog):
    panel, source_store = source_reading(tmp_path, caplog)
    folder, store = stored_again(tmp_path, panel)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    chosen = (*flags(panel, source_store, tmp_path / "r.csv"), "--runs-dir", str(elsewhere))
    caplog.clear()
    assert read(tmp_path, folder, store, flags=chosen) == (2, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert str(elsewhere / "source" / "scores.log") in found
