"""`panel --reuse` end to end: a source of another run, the runs root, the reused file's writes."""

from __future__ import annotations

import dataclasses
import io
import logging
import re
import shutil
from pathlib import Path

import pytest

from bko.evaluate.__main__ import main
from bko.evaluate.classifier import Model
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, load
from bko.evaluate.errors import EvaluationError
from bko.evaluate.named_run import NamedRun
from bko.evaluate.panel import panel
from bko.evaluate.reuse import ReuseFiles
from bko.evaluate.rows_read import read_rows
from bko.evaluate.run_folder import read_folder
from tests.test_evaluate_panel import FAST_PANEL
from tests.test_evaluate_reuse import (
    ARMS,
    COPIED,
    REUSING,
    context,
    edit_scores,
    flags,
    messages,
    read,
    source_reading,
    stored,
    stored_again,
)
from tests.test_evaluate_shared import FORMAT


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

FEWER = dataclasses.replace(
    REUSING,
    arms=("none", "real", "class-weight", "prior-shift"),
    candidate="real",
    comparators=("none", "class-weight", "prior-shift"),
)
"""`REUSING` less `smote`: the run of another family, whose arms the reading's only overlap."""


def with_fewer(tmp_path: Path) -> Context:
    """The reading's context, with `FEWER` registered as the run `fewer`."""
    ctx = context(tmp_path, REUSING, ARMS, FAST_PANEL)
    return dataclasses.replace(ctx, runs={**ctx.runs, "fewer": NamedRun(FEWER)})


def ran(tmp_path: Path, ctx: Context, argv: list[str]) -> str:
    """Run `argv` with `ctx` over the fixture data; it exits 0; return its stdout."""
    out = io.StringIO()
    assert main([*argv, "--data-dir", str(tmp_path / "data")], context=ctx, out=out) == 0
    return out.getvalue()


def logged(caplog, folder: Path, text: str) -> None:
    """Write `text` as `folder`'s `scores.csv` and the captured records as its `scores.log`."""
    (folder / "scores.csv").write_text(text, encoding="utf-8")
    lines = "".join(FORMAT.format(record) + "\n" for record in caplog.records)
    lines = re.sub(r"(versions commit=\S+ dirty=)\S+", r"\g<1>false", lines)
    (folder / "scores.log").write_text(lines, encoding="utf-8")
    caplog.clear()


def fewer_source(tmp_path: Path, caplog) -> tuple[Path, Path]:
    """A `panel` reading of the run `fewer`, in `fewer-panel`, and the store it read."""
    ctx = with_fewer(tmp_path)
    caplog.set_level(logging.INFO)
    folder, panel_folder, store = (tmp_path / n for n in ("fewer", "fewer-panel", "fewer-rows"))
    for each in (folder, panel_folder, store):
        each.mkdir()
    store /= "rows.jsonl"
    caplog.clear()
    logged(caplog, folder, ran(tmp_path, ctx, ["score", "fewer"]))
    ran(tmp_path, ctx, ["rows", "fewer", "--folder", str(folder), "--rows", str(store)])
    caplog.clear()
    text = ran(tmp_path, ctx, ["panel", "fewer", "--folder", str(folder), "--rows", str(store)])
    logged(caplog, panel_folder, text)
    return panel_folder, store


def test_a_source_of_another_run_copies_its_shared_arms_and_computes_the_rest(tmp_path, caplog):
    panel_folder, source_store = fewer_source(tmp_path, caplog)
    folder, store = stored(tmp_path, caplog, "run")
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    full = ran(tmp_path, with_fewer(tmp_path), argv)
    caplog.set_level(logging.INFO)
    caplog.clear()
    sink = tmp_path / "reused.csv"
    reused = ran(tmp_path, with_fewer(tmp_path), [*argv, *flags(panel_folder, source_store, sink)])
    assert reused == full
    for seed in REUSING.holdout_seeds:
        for model in FAST_PANEL:
            line = f"panel computed holdout={seed} arm=smote model={model} differs=arm"
            assert line + (" canary=no" if model is Model.LR else "") in caplog.messages
    arms = {line.split(",")[1] for line in sink.read_text(encoding="utf-8").splitlines()[1:]}
    assert arms == {"none", "real"}


def test_a_reading_logs_its_source_its_canaries_and_its_tally(tmp_path, caplog):
    panel_folder, source_store = source_reading(tmp_path, caplog)
    folder, store = stored_again(tmp_path, panel_folder)
    caplog.set_level(logging.INFO)
    sink = tmp_path / "reused.csv"
    assert read(tmp_path, folder, store, flags=flags(panel_folder, source_store, sink))[0] == 0
    (opening,) = messages(caplog, "panel reuse source=")
    pattern = rf"panel reuse source={re.escape(str(panel_folder))} scores_sha256=[0-9a-f]{{64}}"
    pattern += rf" rows_sha256=[0-9a-f]{{64}} folder={re.escape(str(folder))}"
    assert re.fullmatch(pattern, opening)
    canaries = messages(caplog, "panel canary ")
    assert len(canaries) == len(REUSING.holdout_seeds) * len(COPIED)
    assert all(re.fullmatch(r"panel canary holdout=\d arm=\S+ rows=[1-9]\d*", c) for c in canaries)
    copied = len(REUSING.holdout_seeds) * len(COPIED) * (len(FAST_PANEL) - 1)
    computed = len(messages(caplog, "panel computed "))
    assert caplog.messages[-2:] == [
        f"panel reuse reused={copied} computed={computed}",
        f"panel done holdouts={len(REUSING.holdout_seeds)}",
    ]


def test_the_runs_dir_flag_names_the_root_a_source_folder_sits_under(tmp_path, caplog):
    panel_folder, source_store = source_reading(tmp_path, caplog)
    folder, store = stored(tmp_path, caplog, "run")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.move(tmp_path / "source", elsewhere / "source")
    sink = tmp_path / "reused.csv"
    chosen = (*flags(panel_folder, source_store, sink), "--runs-dir", str(elsewhere))
    assert read(tmp_path, folder, store, flags=chosen)[0] == 0
    assert sink.exists()


def test_runs_dir_without_reuse_is_refused(tmp_path, caplog):
    code = read(tmp_path, tmp_path / "f", tmp_path / "s.jsonl", flags=("--runs-dir", "."))
    assert code == (2, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == "panel reads --runs-dir only for a --reuse source's folder, so it needs --reuse"


def test_a_refused_reading_leaves_no_reused_file_and_a_rerun_writes_it(tmp_path, caplog):
    panel_folder, source_store = source_reading(tmp_path, caplog)
    texts = {
        name: (panel_folder / name).read_text("utf-8") for name in ("scores.csv", "scores.log")
    }

    def changed(text: str) -> str:
        found = re.search(r"^1,smote,augmented,recall,all,(\S*)$", text, flags=re.MULTILINE)
        assert found is not None
        return text.replace(found[0], "1,smote,augmented,recall,all,-1.0")

    edit_scores(panel_folder, changed)
    folder, store = stored_again(tmp_path, panel_folder)
    sink = tmp_path / "reused.csv"
    caplog.set_level(logging.INFO)
    # Holdout 0 passes every check and copies rows; holdout 1's canary refuses the source.
    assert read(tmp_path, folder, store, flags=flags(panel_folder, source_store, sink)) == (3, "")
    assert messages(caplog, "panel reused holdout=0 ")
    assert not sink.exists()
    for name, text in texts.items():
        (panel_folder / name).write_text(text, encoding="utf-8")
    assert read(tmp_path, folder, store, flags=flags(panel_folder, source_store, sink))[0] == 0
    assert sink.exists()


def test_a_library_reuse_needs_a_runs_root(tmp_path, caplog):
    folder, store = stored(tmp_path, caplog, "run")
    ctx = context(tmp_path, REUSING, ARMS, FAST_PANEL)
    data = load(Dataset.UCI, tmp_path / "data", ctx)
    files = ReuseFiles(tmp_path / "p", tmp_path / "s", tmp_path / "r.csv")
    with pytest.raises(EvaluationError, match="needs one"):
        panel(
            read_folder(folder),
            read_rows(store),
            store=store,
            run="e1",
            experiment=REUSING,
            data=data,
            arms=ARMS,
            models=FAST_PANEL,
            uci=True,
            reuse=files,
        )
