"""`panel --reuse`: a model's rows copied from an earlier reading whose inputs are equal."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import logging
import re
import stat
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest

from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, number, training_set, unit_weights
from bko.baselines.request import Stratum
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec, digested
from bko.evaluate.__main__ import main
from bko.evaluate.bench_classifier import SCORED
from bko.evaluate.classifier import Factory, Model
from bko.evaluate.context import Context
from bko.evaluate.data import Data, Dataset, held_split, load
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import Experiment, Removal, flagged
from bko.evaluate.fit_memo import frame_digest, training_columns
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.prepare import prepared, split_line
from bko.evaluate.reuse import REUSED_HEADER, Reuse, model_measures, model_rows, model_settings
from bko.evaluate.reuse_source import UNSTABLE, Source, opened
from bko.evaluate.rows_read import RowsLine, frame_of
from bko.evaluate.scores import CALIBRATION_MEASURES, Measure, Scope, Score, suffixed
from bko.evaluate.scores import Source as ScoreSource
from bko.evaluate.shift import prior_shift
from tests._evaluate_bko_fixtures import NARROW
from tests._evaluate_fixtures import FAST_ARMS
from tests.test_evaluate_panel import FAST_PANEL, less_panel
from tests.test_evaluate_shared import FORMAT, rescorer, run_folder


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

REUSING = dataclasses.replace(
    NARROW,
    arms=("none", "real", "class-weight", "prior-shift", "smote"),
    candidate="smote",
    comparators=("none", "class-weight", "prior-shift"),
    criteria=(),
    replica_arms=(),
    removal=Removal(("<55", "male", 1), 0.5),
    decontaminate=False,
)
"""A run with a removal, so `real` adds rows, and each kind of arm `panel` answers: regenerated
controls, two of them excluded from reuse, and a stored baseline."""

ARMS: Mapping[str, Runner] = {
    **{name: FAST_ARMS[name] for name in ("none", "class-weight", "smote")},
    "prior-shift": prior_shift,
}

COPIED = ("none", "real", "smote")
"""The arms of `REUSING` whose rows a source reading of equal inputs gives."""

NEVER_COPIED = ("class-weight", "prior-shift")
"""The arms whose rows no source gives, spelled out rather than read from `EXCLUDED`."""

PLAIN = dataclasses.replace(
    NARROW,
    arms=("none", "smote"),
    candidate="smote",
    comparators=("none",),
    criteria=(),
    replica_arms=(),
    decontaminate=False,
    flagged_cell=("<55", "female", 1),
)
"""A run whose experiment fields can each change alone into a valid experiment."""

PLAIN_ARMS: Mapping[str, Runner] = {name: FAST_ARMS[name] for name in ("none", "smote")}


class FitSpy:
    """Each panel factory, recording the holdout, arm and model of every fit made through it."""

    def __init__(self, models: Mapping[Model, Factory] = FAST_PANEL) -> None:
        self.fits: list[tuple[int, str, Model]] = []
        self.models = {model: self._spied(model, factory) for model, factory in models.items()}

    def _spied(self, model: Model, factory: Factory) -> Factory:
        def spied(frame: FrameSpec):
            scored = SCORED.get()
            if scored is not None:
                self.fits.append((*scored, model))
            return factory(frame)

        return spied

    def fitted(self, arm: str) -> set[Model]:
        """The models fitted for `arm`."""
        return {model for _, found, model in self.fits if found == arm}


def context(tmp_path: Path, experiment: Experiment, arms: Mapping[str, Runner], models) -> Context:
    """The run's context, with `models` as its panel and `tmp_path` as its runs root."""
    ctx = rescorer(experiment=experiment, arms=arms)
    return dataclasses.replace(ctx, panel=models, runs_dir=tmp_path)


def stored(
    tmp_path: Path,
    caplog,
    name: str,
    *,
    experiment: Experiment = REUSING,
    arms: Mapping[str, Runner] = ARMS,
) -> tuple[Path, Path]:
    """A run folder `name` under `tmp_path` and its `rows` store; both exit 0."""
    folder = run_folder(tmp_path, name, caplog, experiment=experiment, arms=arms)
    store = tmp_path / f"{name}-rows" / "rows.jsonl"
    store.parent.mkdir()
    argv = ["rows", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data")]
    assert main(argv, context=rescorer(experiment=experiment, arms=arms), out=io.StringIO()) == 0
    caplog.clear()
    return folder, store


def read(
    tmp_path: Path,
    folder: Path,
    store: Path,
    *,
    experiment: Experiment = REUSING,
    arms: Mapping[str, Runner] = ARMS,
    models: Mapping[Model, Factory] = FAST_PANEL,
    flags: tuple[str, ...] = (),
) -> tuple[int, str]:
    """Run `panel` over `folder` and `store` with `flags`; return its exit code and stdout."""
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data"), *flags]
    out = io.StringIO()
    code = main(argv, context=context(tmp_path, experiment, arms, models), out=out)
    return code, out.getvalue()


def source_reading(
    tmp_path: Path,
    caplog,
    name: str = "source",
    *,
    experiment: Experiment = REUSING,
    arms: Mapping[str, Runner] = ARMS,
    models: Mapping[Model, Factory] = FAST_PANEL,
) -> tuple[Path, Path]:
    """A source: the folder `<name>-panel` holding a `panel` reading of run `name`, and its store.

    Its `scores.log` is written as a run folder's is, with its `versions` line read on a clean
    tree, which the test checkout need not be.
    """
    folder, store = stored(tmp_path, caplog, name, experiment=experiment, arms=arms)
    caplog.set_level(logging.INFO)
    caplog.clear()
    code, text = read(tmp_path, folder, store, experiment=experiment, arms=arms, models=models)
    assert code == 0
    panel = tmp_path / f"{name}-panel"
    panel.mkdir()
    (panel / "scores.csv").write_text(text, encoding="utf-8")
    lines = "".join(FORMAT.format(record) + "\n" for record in caplog.records)
    lines = re.sub(r"(versions commit=\S+ dirty=)\S+", r"\g<1>false", lines)
    (panel / "scores.log").write_text(lines, encoding="utf-8")
    caplog.clear()
    return panel, store


def flags(panel: Path, store: Path, sink: Path) -> tuple[str, ...]:
    """The three `--reuse` flags."""
    return ("--reuse", str(panel), "--reuse-rows", str(store), "--reused", str(sink))


def messages(caplog, prefix: str) -> list[str]:
    """The logged messages starting `prefix`."""
    return [m for m in caplog.messages if m.startswith(prefix)]


def test_equal_inputs_copy_rows_and_the_csv_equals_a_full_reading(tmp_path, caplog):
    spy = FitSpy()
    panel, source_store = source_reading(tmp_path, caplog, models=spy.models)
    folder, store = stored(tmp_path, caplog, "run")
    full = read(tmp_path, folder, store, models=spy.models)
    assert full[0] == 0
    spy.fits.clear()
    sink = tmp_path / "reused.csv"
    reused = read(
        tmp_path, folder, store, models=spy.models, flags=flags(panel, source_store, sink)
    )
    assert reused == full
    for arm in COPIED:
        assert spy.fitted(arm) == {Model.LR}
    for arm in NEVER_COPIED:
        assert spy.fitted(arm) == set(FAST_PANEL)


RUNS: Mapping[str, NamedRun] = {DEFAULT_RUN: NamedRun(PLAIN)}


def plain_source(tmp_path: Path, caplog) -> tuple[Source, Data]:
    """`PLAIN`'s source reading, opened, and its data."""
    panel, store = source_reading(tmp_path, caplog, experiment=PLAIN, arms=PLAIN_ARMS)
    data = load(Dataset.UCI, tmp_path / "data", context(tmp_path, PLAIN, PLAIN_ARMS, FAST_PANEL))
    return opened(panel, store, root=tmp_path, data=data, runs=RUNS), data


def read_log(source: Source) -> str:
    """The source reading's `scores.log`."""
    return (source.panel / "scores.log").read_text(encoding="utf-8")


@dataclasses.dataclass
class Holdout:
    """One holdout's inputs to `Reuse.rows`, built as the harness builds them for `smote`."""

    split: str
    cells: tuple[Stratum, ...]
    kept: pd.DataFrame
    training: pd.DataFrame
    frame: FrameSpec
    settings: dict[Model, str]


def holdout_of(source: Source, data: Data, experiment: Experiment = PLAIN) -> Holdout:
    """Holdout 0's inputs for `smote`, its added rows read from the store."""
    frame = data.frame
    ready = prepared(held_split(data, 0), experiment, axes=frame.cell_axes)
    cells = flagged(ready.ablated.train, experiment, axes=frame.cell_axes)
    line, logged = source.rows.lines[0, "smote"], source.folder.arms[0, "smote"]
    added = frame_of(line, arm_line=logged, frame=frame)
    training = training_set(ready.kept, Baseline(added, unit_weights(ready.kept), {}), frame=frame)
    settings = model_settings(FAST_PANEL, frame)
    return Holdout(split_line(ready.ablated), tuple(cells), ready.kept, training, frame, settings)


def reuse_of(source: Source, case: Holdout, sink: Path, experiment: Experiment = PLAIN) -> Reuse:
    """A `Reuse` of `source` into a reading of `experiment` at `case`'s frame and settings."""
    return Reuse(source, experiment, case.frame, settings=case.settings, sink=sink)


def asked(
    reuse: Reuse, case: Holdout, arm: str = "smote", model: Model = Model.HGB
) -> tuple[Score, ...] | None:
    """`reuse`'s rows of `arm` under `model` at holdout 0 of `case`."""
    reuse.holdout(0, split=case.split, cells=case.cells, kept=case.kept)
    return reuse.rows(arm, model, training=case.training)


CHANGES = {
    "code": "code",
    "pin": "pin",
    "versions": "versions",
    "removal": "experiment",
    "training_fraction": "experiment",
    "synthetic_share": "experiment",
    "cutoff": "experiment",
    "roc": "experiment",
    "holdout": "holdout",
    "split": "split",
    "cells": "cells",
    "settings": "settings",
    "unstable": "settings",
    "training rows": "training",
}


CHANGED_EXPERIMENTS = {
    "removal": dataclasses.replace(PLAIN, removal=Removal(("<55", "female", 1), 0.5)),
    "training_fraction": dataclasses.replace(PLAIN, training_fraction=Fraction(1, 2)),
    "synthetic_share": dataclasses.replace(PLAIN, synthetic_share=Fraction(1, 2)),
    "cutoff": dataclasses.replace(PLAIN, cutoff=0.25),
    "roc": dataclasses.replace(PLAIN, flagged_cell=None),
}
"""The reading's experiment for each change to one of its fields."""


@pytest.mark.parametrize("changed", list(CHANGES))
def test_each_input_changed_alone_misses_and_names_it(tmp_path, caplog, monkeypatch, changed):
    source, data = plain_source(tmp_path, caplog)
    case = holdout_of(source, data)
    caplog.set_level(logging.INFO)
    hit = asked(reuse_of(source, case, tmp_path / "hit.csv"), case)
    assert hit
    assert {score.measure for score in hit} == model_measures(Model.HGB)
    experiment = CHANGED_EXPERIMENTS.get(changed, PLAIN)
    match changed:
        case "code":
            source = dataclasses.replace(source, code="0" * 64)
        case "pin":
            monkeypatch.setenv("OMP_NUM_THREADS", "13")
        case "versions":
            edited = re.sub(r'("scikit-learn": ")[^"]+', r"\g<1>0.0.0", read_log(source))
            (source.panel / "scores.log").write_text(edited, encoding="utf-8")
            store = stored_again(tmp_path, source.panel)[1]
            source = opened(source.panel, store, root=tmp_path, data=data, runs=RUNS)
            assert source.versions["scikit-learn"] == "0.0.0"
        case "holdout":
            source = dataclasses.replace(source, splits={})
        case "split":
            case = dataclasses.replace(case, split=case.split.replace("train=", "train=1"))
        case "cells":
            case = dataclasses.replace(case, cells=(*case.cells, ("<55", "male", 0)))
        case "settings":
            case = dataclasses.replace(case, settings={**case.settings, Model.HGB: "0" * 12})
        case "unstable":
            case = dataclasses.replace(case, settings={**case.settings, Model.HGB: UNSTABLE})
            source = dataclasses.replace(source, settings={**source.settings, "hgb": UNSTABLE})
        case "training rows":
            case = dataclasses.replace(case, training=case.training.iloc[:-1])
    caplog.clear()
    missed = reuse_of(source, case, tmp_path / "miss.csv", experiment)
    assert asked(missed, case) is None
    assert messages(caplog, "panel computed ") == [
        f"panel computed holdout=0 arm=smote model=hgb differs={CHANGES[changed]}"
    ]
    assert (missed.reused, missed.computed) == (0, 1)
    assert not (tmp_path / "miss.csv").exists()


def test_excluded_arms_bench_models_and_decontaminated_runs_are_computed(tmp_path, caplog):
    source, data = plain_source(tmp_path, caplog)
    case = holdout_of(source, data)
    caplog.set_level(logging.INFO)
    sink = tmp_path / "sink.csv"
    # The source and the reading hold equal settings for a bench model, so only `bench` stops it.
    benched = dataclasses.replace(case, settings={**case.settings, Model.TABPFN: "0" * 12})
    theirs = dataclasses.replace(source, settings={**source.settings, "tabpfn": "0" * 12})
    assert asked(reuse_of(theirs, benched, sink), benched, model=Model.TABPFN) is None
    for arm in NEVER_COPIED:
        assert asked(reuse_of(source, case, sink), case, arm=arm) is None
    decontaminated = dataclasses.replace(PLAIN, decontaminate=True)
    assert asked(reuse_of(source, case, sink, decontaminated), case) is None
    theirs = dataclasses.replace(source, experiment=decontaminated)
    assert asked(reuse_of(theirs, case, sink), case) is None
    # A source whose panel lacks a model the reading holds.
    smaller = dataclasses.replace(
        source, settings={k: v for k, v in source.settings.items() if k != "hgb"}
    )
    assert asked(reuse_of(smaller, case, sink), case) is None
    # A source whose run lacks the arm, as a family with other arms would.
    fewer = dataclasses.replace(PLAIN, arms=("none", "tvae"), candidate="tvae")
    assert asked(reuse_of(dataclasses.replace(source, experiment=fewer), case, sink), case) is None
    assert [m.rsplit(" ", 2)[1:] for m in messages(caplog, "panel computed ")] == [
        ["model=tabpfn", "differs=bench"],
        *([["model=hgb", "differs=arm"]] * len(NEVER_COPIED)),
        ["model=hgb", "differs=decontaminate"],
        ["model=hgb", "differs=decontaminate"],
        ["model=hgb", "differs=model-absent"],
        ["model=hgb", "differs=arm"],
    ]
    assert not sink.exists()


def test_a_hits_key_is_its_training_frames_digest_and_the_file_is_written_once(tmp_path, caplog):
    source, data = plain_source(tmp_path, caplog)
    case = holdout_of(source, data)
    sink = tmp_path / "reused.csv"
    reuse = reuse_of(source, case, sink)
    assert asked(reuse, case)
    assert not sink.exists()
    assert reuse.write() == 1
    digest = frame_digest(case.training, training_columns(case.frame))
    assert sink.read_bytes() == f"{REUSED_HEADER}0,smote,hgb,source-panel,{digest}\n".encode()
    assert stat.S_IMODE(sink.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        reuse.write()


def canaried(tmp_path: Path, caplog, edit) -> tuple[Reuse, tuple[Score, ...]]:
    """A `Reuse` of `PLAIN`'s source, its `smote` rows at holdout 0 passed through `edit`, whose
    regression passed every check but `model`; and the source's own rows, as a fit computes them.
    """
    source, data = plain_source(tmp_path, caplog)
    case = holdout_of(source, data)
    rows = source.scores[0, "smote"]
    theirs = dataclasses.replace(source, scores={**source.scores, (0, "smote"): edit(rows)})
    reuse = reuse_of(theirs, case, tmp_path / "reused.csv")
    caplog.set_level(logging.INFO)
    caplog.clear()
    assert asked(reuse, case, model=Model.LR) is None
    assert messages(caplog, "panel computed ") == [
        "panel computed holdout=0 arm=smote model=lr differs=model canary=yes"
    ]
    return reuse, rows


def test_the_canary_logs_the_rows_it_compares(tmp_path, caplog):
    reuse, rows = canaried(tmp_path, caplog, lambda rows: rows)
    reuse.canary("smote", rows)
    assert messages(caplog, "panel canary ") == [
        f"panel canary holdout=0 arm=smote rows={len(model_rows(rows, Model.LR))}"
    ]


def less_last_regression_row(rows: tuple[Score, ...]) -> tuple[Score, ...]:
    """`rows` less their last regression row."""
    last = model_rows(rows, Model.LR)[-1]
    return tuple(row for row in rows if row is not last)


def rescoped(rows: tuple[Score, ...]) -> tuple[Score, ...]:
    """`rows` with their first regression row's scope changed."""
    first = model_rows(rows, Model.LR)[0]
    other = Scope.FLAGGED if first.scope is Scope.ALL else Scope.ALL
    return tuple(dataclasses.replace(r, scope=other) if r is first else r for r in rows)


CANARIES = {
    "length": (less_last_regression_row, r"the regression's \S+ differs from"),
    "scope": (rescoped, r"the regression's \S+ differs from"),
    "no regression row": (
        lambda rows: tuple(r for r in rows if r not in model_rows(rows, Model.LR)),
        r"no regression row to compare, though the source reading of \S+source-panel holds",
    ),
}


@pytest.mark.parametrize("canary", list(CANARIES))
def test_the_canary_refuses_a_source_whose_regression_rows_differ(tmp_path, caplog, canary):
    edit, message = CANARIES[canary]
    reuse, rows = canaried(tmp_path, caplog, edit)
    computed = edit(rows) if canary == "no regression row" else rows
    with pytest.raises(IdentityError, match=rf"holdout 0's smote arm: {message}"):
        reuse.canary("smote", computed)
    assert not messages(caplog, "panel canary ")


def test_excluded_arms_log_their_check_in_a_reading(tmp_path, caplog):
    panel, source_store = source_reading(tmp_path, caplog)
    caplog.set_level(logging.INFO)
    sink = tmp_path / "reused.csv"
    assert (
        read(tmp_path, *stored_again(tmp_path, panel), flags=flags(panel, source_store, sink))[0]
        == 0
    )
    for arm in NEVER_COPIED:
        for model in FAST_PANEL:
            line = f"panel computed holdout=0 arm={arm} model={model} differs=arm"
            line += " canary=no" if model is Model.LR else ""
            assert line in caplog.messages


def stored_again(tmp_path: Path, panel: Path) -> tuple[Path, Path]:
    """The source reading's own run folder and store, read again."""
    name = panel.name.removesuffix("-panel")
    return tmp_path / name, tmp_path / f"{name}-rows" / "rows.jsonl"


def edit_scores(panel: Path, edit) -> None:
    """Rewrite a reading's `scores.csv` through `edit`, and its log's `scores` line to match."""
    path = panel / "scores.csv"
    text = edit(path.read_text(encoding="utf-8"))
    path.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode()).hexdigest()
    log = panel / "scores.log"
    logged = re.sub(r"(: scores rows=\d+ sha256=)\w+", rf"\g<1>{sha}", log.read_text("utf-8"))
    log.write_text(logged, encoding="utf-8")


def test_the_regression_is_always_fitted_and_a_differing_source_is_refused(tmp_path, caplog):
    spy = FitSpy()
    panel, source_store = source_reading(tmp_path, caplog, models=spy.models)

    def changed(text: str) -> str:
        found = re.search(r"^0,smote,augmented,recall,all,(\S*)$", text, flags=re.MULTILINE)
        assert found is not None
        return text.replace(found[0], "0,smote,augmented,recall,all,-1.0")

    edit_scores(panel, changed)
    spy.fits.clear()
    folder, store = stored_again(tmp_path, panel)
    sink = tmp_path / "reused.csv"
    code, text = read(
        tmp_path, folder, store, models=spy.models, flags=flags(panel, source_store, sink)
    )
    assert (code, text) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found.startswith("holdout 0's smote arm: the regression's recall differs")
    assert (0, "smote", Model.LR) in spy.fits


def test_a_reused_model_logs_one_reused_line_and_no_fit_line(tmp_path, caplog):
    panel, source_store = source_reading(tmp_path, caplog)
    caplog.set_level(logging.INFO)
    folder, store = stored_again(tmp_path, panel)
    assert (
        read(tmp_path, folder, store, flags=flags(panel, source_store, tmp_path / "r.csv"))[0] == 0
    )
    for seed in REUSING.holdout_seeds:
        for arm in COPIED:
            reused = messages(caplog, f"panel reused holdout={seed} arm={arm} model=mlp ")
            assert len(reused) == 1
            assert re.fullmatch(r".* source=source-panel key=[0-9a-f]{12}", reused[0])
            assert not messages(caplog, f"fit holdout={seed} arm={arm} model=mlp ")
    assert messages(caplog, "fit holdout=0 arm=class-weight model=mlp ")


def test_reused_csv_lists_each_copied_row_and_is_write_once(tmp_path, caplog):
    panel, source_store = source_reading(tmp_path, caplog)
    folder, store = stored_again(tmp_path, panel)
    sink = tmp_path / "reused.csv"
    assert read(tmp_path, folder, store, flags=flags(panel, source_store, sink))[0] == 0
    written = sink.read_text(encoding="utf-8")
    frame = pd.read_csv(io.StringIO(written), dtype=str)
    assert written.startswith(REUSED_HEADER)
    copied = {
        (str(seed), arm, str(model))
        for seed in REUSING.holdout_seeds
        for arm in COPIED
        for model in FAST_PANEL
        if model is not Model.LR
    }
    assert set(zip(frame["holdout"], frame["arm"], frame["model"], strict=True)) == copied
    assert len(frame) == len(copied)
    assert set(frame["source"]) == {"source-panel"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", key) for key in frame["key"])
    caplog.clear()
    assert read(tmp_path, folder, store, flags=flags(panel, source_store, sink)) == (2, "")
    assert sink.read_text(encoding="utf-8") == written


@pytest.mark.parametrize("given", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_the_three_flags_come_together(tmp_path, caplog, given):
    every = flags(tmp_path / "p", tmp_path / "s", tmp_path / "r.csv")
    chosen = tuple(part for i in given for part in every[2 * i : 2 * i + 2])
    code = read(tmp_path, tmp_path / "f", tmp_path / "s.jsonl", flags=chosen)
    assert code == (2, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == "--reuse, --reuse-rows and --reused are given together or not at all"


def test_a_reading_without_reuse_logs_the_reading_line_and_keeps_its_bytes(tmp_path, caplog):
    folder, store = stored(tmp_path, caplog, "run")
    caplog.set_level(logging.INFO)
    code, text = read(tmp_path, folder, store)
    assert code == 0
    assert less_panel(text) == (folder / "scores.csv").read_text(encoding="utf-8")
    (reading,) = messages(caplog, "panel reading ")
    settings = ",".join(f"{model}:[0-9a-f]{{12}}" for model in FAST_PANEL)
    assert re.fullmatch(
        rf"panel reading code=[0-9a-f]{{64}} pin=[0-9a-f]{{64}} settings={settings}", reading
    )
    at = caplog.messages.index(reading)
    assert caplog.messages[at - 1].startswith("panel rows=")
    assert not messages(caplog, "panel reused ")
    assert not messages(caplog, "panel computed ")


def test_a_stored_arms_rebuilt_training_frame_has_a_drawn_ones_dtypes(tmp_path, caplog):
    source, data = plain_source(tmp_path, caplog)
    frame = data.frame
    line = source.rows.lines[0, "smote"]
    drawn = number(frame_of(line, arm_line=source.folder.arms[0, "smote"], frame=frame))
    drawn = drawn.astype(frame.dtypes)
    csv, sha = digested(drawn)
    rebuilt = frame_of(
        RowsLine(0, "smote", 1, len(drawn), sha, csv),
        arm_line=source.folder.arms[0, "smote"].replace(line.sha256, sha),
        frame=frame,
    )
    for column in frame.columns:
        assert rebuilt[column].dtype == drawn[column].dtype, column
    kept = held_split(data, 0).train
    columns = [*frame.features, frame.label, SAMPLE_WEIGHT]
    digests = {
        frame_digest(
            training_set(kept, Baseline(rows, unit_weights(kept), {}), frame=frame), columns
        )
        for rows in (drawn, rebuilt)
    }
    assert len(digests) == 1


def test_a_measure_whose_name_holds_a_models_suffix_is_not_misfiled():
    # `auc-pr`, `auc-roc` and `calibration-in-the-large` end in a token that is no model's.
    every = [
        Score(0, "smote", ScoreSource.AUGMENTED, suffixed(measure, model), Scope.ALL, 0.5)
        for model in Model
        for measure in (*UTILITY_BASES, Measure.AUC_ROC, *CALIBRATION_MEASURES)
    ]
    every.append(Score(0, "smote", ScoreSource.ADDED, Measure.ROWS, Scope.ALL, 1.0))
    for model in Model:
        chosen = model_rows(every, model)
        assert len(chosen) == len(UTILITY_BASES) + 1 + len(CALIBRATION_MEASURES)
        assert all(score.measure == suffixed(base(score.measure), model) for score in chosen)
    assert {s.measure for s in model_rows(every, Model.LR)} == {
        Measure.RECALL,
        Measure.PRECISION,
        Measure.AUC_PR,
        Measure.AUC_ROC,
        Measure.BRIER,
        Measure.CALIBRATION,
    }
    assert {s.measure for s in model_rows(every, Model.HGB)} == {
        Measure.RECALL_HGB,
        Measure.PRECISION_HGB,
        Measure.AUC_PR_HGB,
        Measure.AUC_ROC_HGB,
        Measure.BRIER_HGB,
        Measure.CALIBRATION_HGB,
    }


UTILITY_BASES = (Measure.RECALL, Measure.PRECISION, Measure.AUC_PR)


def base(measure: Measure) -> Measure:
    """The regression's measure `measure` suffixes, found by matching every model's name."""
    for model in Model:
        for found in (*UTILITY_BASES, Measure.AUC_ROC, *CALIBRATION_MEASURES):
            if suffixed(found, model) == measure:
                return found
    raise AssertionError(measure)
