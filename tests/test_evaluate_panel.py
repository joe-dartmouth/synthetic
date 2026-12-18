"""`python -m bko.evaluate panel`: a folder's stored fills scored under the classifier panel."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from bko.baselines import bench as bench_module
from bko.baselines.errors import BaselineError, ShortfallError
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, number
from bko.baselines.request import Request
from bko.datasets.frames import FrameSpec
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import fit_log, reader_commands
from bko.evaluate import panel as panel_module
from bko.evaluate import rows as rows_module
from bko.evaluate.__main__ import main
from bko.evaluate.classifier import (
    MODELS,
    PANEL,
    Factory,
    Model,
    build,
    build_et,
    build_hgb,
    build_rf,
    build_tabpfn,
)
from bko.evaluate.context import Context
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import Experiment, Removal
from bko.evaluate.fill_store import StoredBaseline
from bko.evaluate.named_run import NamedRun
from bko.evaluate.panel import admitted, models_of
from bko.evaluate.rows import compare_holdout
from bko.evaluate.rows_read import read_rows
from bko.evaluate.run_folder import _extends, read_folder
from bko.evaluate.scores import Measure, Scope, Score, Source
from tests._baselines_fixtures import cell_list
from tests._bench_fixtures import WEIGHTS, opener, weights
from tests._evaluate_bko_fixtures import NARROW
from tests._evaluate_fixtures import FAST_ARMS
from tests.test_evaluate_bench_classifier import FakeRun
from tests.test_evaluate_rows import drop_score, edit_scores
from tests.test_evaluate_shared import edit_log, rescorer, run_folder


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def _small(factory: Factory) -> Factory:
    """`factory` at 5 trees, so a test's forests fit fast."""
    return lambda frame: factory(frame).set_params(model__n_estimators=5)


FAST_PANEL: Mapping[Model, Factory] = {
    **PANEL,
    Model.RF: _small(build_rf),
    Model.ET: _small(build_et),
}
"""`PANEL` in its order, with small forests."""

MIXED = dataclasses.replace(
    NARROW,
    arms=("none", "class-weight", "smote", "bko"),
    candidate="bko",
    comparators=("none", "class-weight", "smote"),
    criteria=(),
    replica_arms=("smote",),
    decontaminate=False,
)
"""A run of each kind of runner `panel` answers: regenerated controls, a stored baseline with a
replica, and a BKO arm. SMOTE's replica copies test records, so the run keeps them."""

MIXED_ARMS = {name: FAST_ARMS[name] for name in ("none", "class-weight", "smote")}

BASES = ("recall", "precision", "auc-pr")
CALIBRATION_BASES = ("brier", "calibration-in-the-large")
SUFFIXES = ("", "-hgb", "-rf", "-et", "-mlp", "-nb")


class Spy:
    """A runner that records each call and answers through `runner`."""

    def __init__(self, runner: Runner) -> None:
        self.runner = runner
        self.calls = 0

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        self.calls += 1
        return self.runner(train, request)


def folder_and_store(
    tmp_path: Path, caplog, experiment: Experiment, arms: Mapping[str, Runner]
) -> tuple[Path, Path]:
    """A run folder of `experiment` under `arms`, and the `rows` store of it; both exit 0."""
    folder = run_folder(tmp_path, "run", caplog, experiment=experiment, arms=arms)
    store = tmp_path / "run-rows" / "rows.jsonl"
    store.parent.mkdir()
    argv = ["rows", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data")]
    out = io.StringIO()
    assert main(argv, context=rescorer(experiment=experiment, arms=arms), out=out) == 0
    caplog.clear()
    return folder, store


def paneled(
    tmp_path: Path,
    folder: Path,
    store: Path,
    *,
    experiment: Experiment,
    arms: Mapping[str, Runner],
    models: Mapping[Model, Factory] = FAST_PANEL,
    flags: tuple[str, ...] = (),
) -> tuple[int, str]:
    """Run `panel` over `folder` and `store` with `flags`; return its exit code and stdout."""
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data"), *flags]
    ctx = dataclasses.replace(rescorer(experiment=experiment, arms=arms), panel=models)
    out = io.StringIO()
    code = main(argv, context=ctx, out=out)
    return code, out.getvalue()


def error(caplog) -> str:
    """The one ERROR line logged."""
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    return found


PANEL_MEASURES = frozenset(
    {
        *(f"{base}-{model}" for model in ("rf", "et", "mlp", "nb") for base in BASES),
        *(f"{base}{suffix}" for suffix in SUFFIXES for base in CALIBRATION_BASES),
    }
)
"""The augmented measures only `panel` writes, spelled out rather than read from `admitted`."""


def less_panel(text: str) -> str:
    """A scores CSV without the augmented rows of `PANEL_MEASURES`."""
    lines = text.splitlines(keepends=True)
    kept = [lines[0]]
    for line in lines[1:]:
        _, _, source, measure, _, _ = line.split(",")
        if not (source == "augmented" and measure in PANEL_MEASURES):
            kept.append(line)
    return "".join(kept)


@pytest.mark.parametrize(
    ("folder", "current", "extends"),
    [
        ("lr,hgb", "lr,hgb,rf,et,mlp,nb", True),
        ("lr,hgb", "lr,hgb", True),
        ("lr,hgb", "lr,rf", False),
        ("lr,hgb", "hgb,lr,rf", False),
        ("lr,hgb", "lr", False),
        ("", "lr", False),
        ("", "", False),
        ("lr,h", "lr,hgb", False),
        ("lr,hgb", "lr,hgbx", False),
    ],
)
def test_a_current_models_list_extends_a_folders_only_from_its_end(folder, current, extends):
    assert _extends(folder, current) is extends


def test_panel_scores_every_model_and_check_2_accepts_its_models_list(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    with caplog.at_level(logging.INFO):
        code, text = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS)
    assert code == 0
    assert " models=lr,hgb,rf,et,mlp,nb" in caplog.text
    augmented = {line.split(",")[3] for line in text.splitlines()[1:] if ",augmented," in line}
    for model in PANEL:
        suffix = "" if model is Model.LR else f"-{model}"
        expected = {f"{m}{suffix}" for m in ("recall", "precision", "auc-pr", "brier")}
        assert expected | {f"calibration-in-the-large{suffix}"} <= augmented


@pytest.mark.parametrize(
    "models",
    [
        {Model.LR: build, Model.RF: build_rf},
        {Model.HGB: build_hgb, Model.LR: build, Model.RF: build_rf},
        {Model.LR: build},
    ],
    ids=["lr,rf", "hgb,lr,rf", "lr"],
)
def test_check_2_refuses_a_models_list_the_folders_is_not_a_prefix_of(tmp_path, caplog, models):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    code = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS, models=models)
    assert code == (3, "")
    names = ",".join(models)
    assert re.fullmatch(
        rf"{re.escape(str(folder))}'s models=lr,hgb is not a prefix of the run 'e1''s"
        rf" models={names}",
        error(caplog),
    )


def test_check_2_refuses_an_edited_fill_to(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    edited = dataclasses.replace(MIXED, fill_to=MIXED.fill_to + 1)
    assert paneled(tmp_path, folder, store, experiment=edited, arms=MIXED_ARMS) == (3, "")
    assert re.fullmatch(
        rf"the experiment lines of {re.escape(str(folder))} and the run 'e1' now differ:"
        rf" \{{'fill_to': \('{MIXED.fill_to}', '{MIXED.fill_to + 1}'\)\}}",
        error(caplog),
    )


def test_panel_answers_baselines_from_the_store(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    spies = {name: Spy(runner) for name, runner in MIXED_ARMS.items()}
    code, _ = paneled(tmp_path, folder, store, experiment=MIXED, arms=spies)
    assert code == 0
    assert spies["smote"].calls == 0
    holdouts = len(MIXED.holdout_seeds)
    assert spies["none"].calls == spies["class-weight"].calls == holdouts


def test_panel_output_less_panel_rows_is_the_folders_scores_csv(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    with caplog.at_level(logging.INFO):
        code, text = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS)
    assert code == 0
    assert text != (folder / "scores.csv").read_text(encoding="utf-8")
    assert less_panel(text) == (folder / "scores.csv").read_text(encoding="utf-8")
    assert "panel holdout=1 differing=0 partial=0 subsampled=false" in caplog.messages
    assert caplog.messages[-1] == f"panel done holdouts={len(MIXED.holdout_seeds)}"
    sha = hashlib.sha256(store.read_bytes()).hexdigest()
    assert f"panel rows={store} sha256={sha}" in caplog.messages
    scores_line = next(m for m in caplog.messages if m.startswith("scores rows="))
    assert scores_line.endswith(" matches_folder=false")
    fits = [m for m in caplog.messages if m.startswith("fit holdout=")]
    assert len(fits) == len(MIXED.holdout_seeds) * len(MIXED.arms)
    assert "fit holdout=0 arm=smote model=mlp n_iter=15 converged=false" in fits


MOVED_LR = {Model.LR: lambda frame: build(frame).set_params(model__C=0.01)}
MOVED_HGB = {Model.HGB: lambda frame: build(frame).set_params(model__C=0.01)}
"""A moved boosting model: the fixture's boosting fits rank every test record alike, so a
regression stands in for it."""


@pytest.mark.parametrize(
    ("moved", "measure"),
    [(MOVED_LR, r"[a-z-]+"), (MOVED_HGB, r"[a-z-]+-hgb")],
    ids=["regression", "boosting"],
)
def test_a_moved_regression_or_boosting_value_exits_3(tmp_path, caplog, moved, measure):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    models = {**FAST_PANEL, **moved}
    code = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS, models=models)
    assert code == (3, "")
    assert re.fullmatch(
        rf"holdout 0's score \(0, '\S+', 'augmented', '{measure}', '\S+'\) reads .*", error(caplog)
    )


def test_a_calibration_key_the_folder_holds_must_match():
    def brier(value: float) -> list[Score]:
        return [Score(0, "none", Source.AUGMENTED, Measure.BRIER, Scope.ALL, value)]

    assert compare_holdout(brier(0.1), [], holdout=0, admitted=admitted, sampled=False) == 0
    with pytest.raises(IdentityError, match=r"reads '0.1', the folder's '0.2'"):
        compare_holdout(brier(0.1), brier(0.2), holdout=0, admitted=admitted, sampled=False)


def test_a_replica_fill_comes_from_the_store(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    lines = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        if line.get("arm") == "smote-replica" and line["holdout"] == 1:
            line["csv"] = line["csv"].replace("\n", "\r\n", 1)
    store.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS) == (3, "")
    assert error(caplog).startswith("holdout 1's smote-replica csv does not hash to its sha256")


def shorting(runner: Runner, *, last: bool) -> Runner:
    """`runner`'s rows but the first cell's, reported short.

    With `last`, every attempt is short, so a gap fill keeps its last attempt's rows. Otherwise
    each call returns its rows whole.
    """

    def short(train: pd.DataFrame, request: Request) -> Baseline:
        full = runner(train, request)
        if not last or not len(full.added):
            return full
        cell, *_ = request.quota
        keep = [stratum != cell for stratum in cell_list(full.added)]
        missing = {"/".join(map(str, cell)): request.quota[cell]}
        kept = Baseline(number(full.added.loc[keep]), full.weights, {"short": missing})
        msg = f"short of {missing}"
        raise ShortfallError(msg, missing, kept.added, kept)

    return short


def arm_lines(caplog, name: str) -> list[str]:
    """Every `arm` line of the arm `name` logged."""
    return [m for m in caplog.messages if m.startswith("arm ") and f" arm={name} " in m]


def reproduces(
    tmp_path: Path, caplog, experiment: Experiment, arms: Mapping[str, Runner], name: str
) -> list[str]:
    """Store `experiment`'s folder, run `panel` with `name` spied; return `name`'s `arm` lines.

    Asserts that `panel` exits 0, never calls `name`'s runner, logs each of its `arm` lines as the
    folder does and logs no `shortfall` line.
    """
    folder, store = folder_and_store(tmp_path, caplog, experiment, arms)
    spy = Spy(arms[name])
    with caplog.at_level(logging.INFO):
        code, _ = paneled(tmp_path, folder, store, experiment=experiment, arms={**arms, name: spy})
    assert code == 0
    assert spy.calls == 0
    logged = sorted(line for key, line in read_folder(folder).arms.items() if key[1] == name)
    assert sorted(arm_lines(caplog, name)) == logged
    assert not [m for m in caplog.messages if m.startswith("shortfall ")]
    return logged


ONLY_CART = dataclasses.replace(
    NARROW, arms=("none", "cart"), candidate="cart", comparators=("none",), criteria=()
)


def test_a_last_attempt_partial_fill_reproduces_its_arm_line(tmp_path, caplog):
    arms = {"none": FAST_ARMS["none"], "cart": shorting(FAST_ARMS["cart"], last=True)}
    logged = reproduces(tmp_path, caplog, ONLY_CART, arms, "cart")
    attempts = ONLY_CART.attempts
    assert all(f" attempt={attempts} " in line and '"short": {' in line for line in logged)
    partial = [m for m in caplog.messages if m.startswith("panel holdout=")]
    assert partial
    assert all(" partial=1 " in m for m in partial)


THIN = dataclasses.replace(
    NARROW,
    arms=("none", "smote"),
    candidate="smote",
    comparators=("none",),
    criteria=(),
    removal=Removal(("<55", "female", 1), 0.75),
    decontaminate=False,
)
"""A run whose removal leaves `<55 female 1` one training record: SMOTE's shortfall there is
structural."""


def test_a_structural_partial_fill_reproduces_its_arm_line(tmp_path, caplog):
    arms = {"none": FAST_ARMS["none"], "smote": FAST_ARMS["smote"]}
    logged = reproduces(tmp_path, caplog, THIN, arms, "smote")
    assert all(" attempt=1 " in line and '"short": {' in line for line in logged)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("log_sha256", "0" * 64, r"the store's log_sha256 0{64} is not \S+'s \w+"),
        ("folder", "other", r"the store names the folder 'other', not 'run'"),
    ],
)
def test_panel_refuses_a_store_of_another_folder(tmp_path, caplog, field, value, message):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    lines = store.read_text(encoding="utf-8").splitlines(keepends=True)
    header = json.loads(lines[0])
    header[field] = value
    store.write_text(json.dumps(header) + "\n" + "".join(lines[1:]), encoding="utf-8")
    assert paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS) == (3, "")
    assert re.fullmatch(message, error(caplog))


def test_a_stored_baseline_refuses_outside_a_fill(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    stored = StoredBaseline("smote", read_rows(store).lines, read_folder(folder))
    with pytest.raises(EvaluationError, match="inside a harness fill"):
        stored(pd.DataFrame(), Request(frame=UCI_FRAME))


def test_admitted_holds_rows_keys_and_the_panel_and_calibration_measures():
    def key(measure: Measure, source: Source = Source.AUGMENTED) -> tuple[int, str, str, str, str]:
        return (0, "none", source.value, measure.value, "all")

    assert admitted(key(Measure.RECALL_RF))
    assert admitted(key(Measure.AUC_PR_NB))
    assert admitted(key(Measure.BRIER))
    assert admitted(key(Measure.CALIBRATION_HGB))
    assert not admitted(key(Measure.RECALL))
    assert not admitted(key(Measure.AUC_PR_HGB))
    assert admitted(key(Measure.AUC_ROC_MLP))
    assert not admitted(key(Measure.AUC_ROC_HGB))
    assert admitted(key(Measure.HELD_OUT_RATIO, Source.HELD_OUT))
    assert admitted(key(Measure.FLAGGED_FINGERPRINT, Source.HELD_OUT))
    assert not admitted(key(Measure.RECALL_RF, Source.REPLICA))
    assert set(MODELS) < set(PANEL)


def test_panel_help_exits_0():
    with pytest.raises(SystemExit) as stopped:
        main(["panel", "--help"])
    assert stopped.value.code == 0


def test_the_context_scores_the_whole_panel_by_default():
    assert Context().panel is PANEL


def test_shared_and_rows_keep_check_2_exact_on_models(tmp_path, caplog):
    folder, _ = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    ctx = dataclasses.replace(rescorer(experiment=MIXED, arms=MIXED_ARMS), models=FAST_PANEL)
    data = ["--data-dir", str(tmp_path / "data")]
    expected = (
        rf"the experiment lines of {re.escape(str(folder))} and the run 'e1' now differ:"
        r" \{'models': \('lr,hgb', 'lr,hgb,rf,et,mlp,nb'\)\}"
    )
    for argv in (
        ["shared", "--folder", str(folder), *data],
        ["rows", "--folder", str(folder), "--rows", str(tmp_path / "again.jsonl"), *data],
    ):
        caplog.clear()
        assert main(argv, context=ctx, out=io.StringIO()) == 3
        assert re.fullmatch(expected, error(caplog))


def without_models(folder: Path, store: Path) -> None:
    """Drop `models=` from the folder's `experiment` line and rebind the store to the new log."""
    edit_log(folder, "experiment run=", lambda line: re.sub(r" models=\S+", "", line))
    lines = store.read_text(encoding="utf-8").splitlines(keepends=True)
    header = json.loads(lines[0])
    header["log_sha256"] = hashlib.sha256((folder / "scores.log").read_bytes()).hexdigest()
    store.write_text(json.dumps(header) + "\n" + "".join(lines[1:]), encoding="utf-8")


def test_a_folder_naming_no_models_is_refused_by_panel_and_rows(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    without_models(folder, store)
    assert paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS) == (3, "")
    assert error(caplog) == f"{folder}'s experiment line holds no models"
    caplog.clear()
    argv = ["rows", "--folder", str(folder), "--rows", str(tmp_path / "again.jsonl")]
    argv += ["--data-dir", str(tmp_path / "data")]
    ctx = rescorer(experiment=MIXED, arms=MIXED_ARMS)
    assert main(argv, context=ctx, out=io.StringIO()) == 3
    assert error(caplog).endswith("only one names models, which has no assumed value")


def test_a_folder_rows_passes_without_a_held_out_key_also_passes_panel(tmp_path, caplog):
    folder = run_folder(tmp_path, "run", caplog, experiment=MIXED, arms=MIXED_ARMS)
    drop_score(folder, "1,none,held-out,")
    store = tmp_path / "rows.jsonl"
    argv = ["rows", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data")]
    ctx = rescorer(experiment=MIXED, arms=MIXED_ARMS)
    assert main(argv, context=ctx, out=io.StringIO()) == 0
    code, _ = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS)
    assert code == 0


def test_a_subsampled_holdout_lets_a_replica_fidelity_row_differ(tmp_path, caplog, monkeypatch):
    folder = run_folder(tmp_path, "run", caplog, experiment=MIXED, arms=MIXED_ARMS)
    edit_scores(folder, "1,smote,replica,quality,all,", "0.123")
    monkeypatch.setattr(rows_module, "SUBSAMPLED_ABOVE", 100)
    store = tmp_path / "rows.jsonl"
    argv = ["rows", "--folder", str(folder), "--rows", str(store)]
    argv += ["--data-dir", str(tmp_path / "data")]
    ctx = rescorer(experiment=MIXED, arms=MIXED_ARMS)
    assert main(argv, context=ctx, out=io.StringIO()) == 0
    caplog.clear()
    with caplog.at_level(logging.INFO):
        code, _ = paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS)
    assert code == 0
    assert "panel holdout=0 differing=0 partial=0 subsampled=true" in caplog.messages
    assert "panel holdout=1 differing=1 partial=0 subsampled=true" in caplog.messages
    assert any(
        re.fullmatch(
            r"rows differing holdout=1 key=1,smote,replica,quality,all ours=\S+ theirs=0.123", m
        )
        for m in caplog.messages
    )


def test_panel_scores_inside_one_thread_for_every_pool(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    limits: list[dict[str, object]] = []
    real = panel_module.threadpool_limits

    def spy(**kwargs):
        limits.append(kwargs)
        return real(**kwargs)

    seen: list[list[dict[str, object]]] = []
    rescore = panel_module.rescore

    def inside(*args, **kwargs):
        seen.append(list(limits))
        return rescore(*args, **kwargs)

    monkeypatch.setattr(panel_module, "threadpool_limits", spy)
    monkeypatch.setattr(panel_module, "rescore", inside)
    assert paneled(tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS)[0] == 0
    assert seen == [[{"limits": 1}]]


def refusing_once(runner: Runner) -> Runner:
    """`runner`, refusing each fill's first seed, so every fill returns attempt 2 on every run."""
    first: dict[tuple[int, str], int] = {}

    def refuse(train: pd.DataFrame, request: Request) -> Baseline:
        fill = CURRENT_FILL.get()
        assert fill is not None
        if first.setdefault((fill.holdout, fill.kind), request.seed) == request.seed:
            msg = "refused at the first seed"
            raise BaselineError(msg)
        return runner(train, request)

    return refuse


def test_a_fill_stored_at_a_later_attempt_replays_its_refusals(tmp_path, caplog):
    arms = {"none": FAST_ARMS["none"], "cart": refusing_once(FAST_ARMS["cart"])}
    logged = reproduces(tmp_path, caplog, ONLY_CART, arms, "cart")
    assert all(" attempt=2 " in line and '"short"' not in line for line in logged)
    replays = [m for m in caplog.messages if m.startswith("replay ")]
    assert sorted(replays) == sorted(
        f"replay holdout={seed} arm=cart attempt=1" for seed in ONLY_CART.holdout_seeds
    )
    assert not [r for r in caplog.records if r.getMessage().startswith("retry ")]


FLAGGED = dataclasses.replace(
    MIXED,
    arms=("none", "class-weight", "smote"),
    candidate="smote",
    comparators=("none", "class-weight"),
    flagged_cell=("<55", "female", 1),
)
"""`MIXED` without its BKO arm, flagging one cell by name, so every model writes ROC AUC."""


def test_a_flagged_cell_run_passes_rows_shared_and_panel_with_its_auc_roc_rows(tmp_path, caplog):
    folder = run_folder(tmp_path, "run", caplog, experiment=FLAGGED, arms=MIXED_ARMS)
    recorded = (folder / "scores.csv").read_text(encoding="utf-8")
    assert ",augmented,auc-roc-hgb," in recorded
    store = tmp_path / "run-rows" / "rows.jsonl"
    store.parent.mkdir()
    data = ["--data-dir", str(tmp_path / "data")]
    ctx = rescorer(experiment=FLAGGED, arms=MIXED_ARMS)
    for argv in (
        ["rows", "--folder", str(folder), "--rows", str(store), *data],
        ["shared", "--folder", str(folder), *data],
    ):
        out = io.StringIO()
        assert main(argv, context=ctx, out=out) == 0
        assert out.getvalue() == recorded
    code, text = paneled(tmp_path, folder, store, experiment=FLAGGED, arms=MIXED_ARMS)
    assert code == 0
    augmented = {line.split(",")[3] for line in text.splitlines()[1:] if ",augmented," in line}
    assert {"auc-roc", "auc-roc-hgb", "auc-roc-rf", "auc-roc-et", "auc-roc-mlp"} < augmented
    assert "auc-roc-nb" in augmented


TABPFN_PANEL: Mapping[Model, Factory] = {**FAST_PANEL, Model.TABPFN: build_hgb}
"""`FAST_PANEL` with the boosting model standing in for TabPFN, so no tool runs."""


@contextmanager
def not_held(platform: str | None = None) -> Generator[str]:
    """`fit_log.held_awake` on a host that holds nothing awake."""
    yield "none"


def tabpfn_family(monkeypatch, tmp_path: Path) -> None:
    """Make the run named `e1` a TabPFN family, on mains power, held awake by nothing.

    The checkout's `bench/` is `tmp_path`'s, holding TabPFN's environment's interpreter.
    """
    monkeypatch.setattr(panel_module, "EXTRA", {"e1": (Model.TABPFN,)})
    monkeypatch.setattr(fit_log, "power", lambda: "mains")
    monkeypatch.setattr(fit_log, "held_awake", not_held)
    python = tmp_path / "bench" / "tabpfn" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(bench_module, "bench_root", lambda: tmp_path / "bench")


def test_a_tabpfn_familys_run_is_scored_under_tabpfn(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    fits = tmp_path / "fits.jsonl"
    argv = ["panel", "--folder", str(folder), "--rows", str(store), "--fits", str(fits)]
    argv += ["--data-dir", str(tmp_path / "data")]
    ctx = dataclasses.replace(rescorer(experiment=MIXED, arms=MIXED_ARMS), panel=TABPFN_PANEL)
    out = io.StringIO()
    with caplog.at_level(logging.INFO):
        assert main(argv, context=ctx, out=out) == 0
    assert " models=lr,hgb,rf,et,mlp,nb,tabpfn" in caplog.text
    augmented = {line.split(",")[3] for line in out.getvalue().splitlines()[1:]}
    assert {"recall-tabpfn", "auc-pr-tabpfn", "brier-tabpfn"} <= augmented
    assert f"fits path={fits} lines=0 sha256=" in caplog.text


UNIT = dataclasses.replace(MIXED, arms=("none", "smote", "bko"), comparators=("none", "smote"))
"""`MIXED` less `class-weight`, whose weights TabPFN refuses: every arm trains on unit weights."""


def test_a_tabpfn_familys_fits_each_write_a_fits_line(tmp_path, caplog, monkeypatch):
    arms = {name: FAST_ARMS[name] for name in ("none", "smote")}
    folder, store = folder_and_store(tmp_path, caplog, UNIT, arms)
    tabpfn_family(monkeypatch, tmp_path)
    root = tmp_path / "bench"
    (root / "tabpfn" / "predict.py").write_text("# a fake predict.py\n", encoding="utf-8")
    (root / "tabpfn" / "requirements.txt").write_text("tabpfn==10.3.0\n", encoding="utf-8")
    run = FakeRun()

    def tabpfn(frame: FrameSpec) -> Pipeline:
        pipeline = build_tabpfn(frame)
        pipeline.set_params(
            model__weights=weights(),
            model__data_dir=tmp_path / "data",
            model__root=root,
            model__open_url=opener(WEIGHTS),
            model__run=run,
        )
        return pipeline

    fits = tmp_path / "fits.jsonl"
    argv = ["panel", "--folder", str(folder), "--rows", str(store), "--fits", str(fits)]
    argv += ["--data-dir", str(tmp_path / "data")]
    panel = {**FAST_PANEL, Model.TABPFN: tabpfn}
    ctx = dataclasses.replace(rescorer(experiment=UNIT, arms=arms), panel=panel)
    with caplog.at_level(logging.INFO):
        assert main(argv, context=ctx, out=io.StringIO()) == 0
    lines = [json.loads(text) for text in fits.read_text(encoding="utf-8").splitlines()]
    expected = [(seed, arm) for seed in UNIT.holdout_seeds for arm in UNIT.arms]
    assert sorted((line["holdout"], line["arm"]) for line in lines) == sorted(expected)
    assert {line["tool"] for line in lines} == {"tabpfn"}
    assert all(line["error"] is None for line in lines)
    assert len(run.calls) == 2 * len(lines)


def test_a_tabpfn_familys_slice_is_scored_under_tabpfn():
    whole = NamedRun(dataclasses.replace(MIXED, holdout_seeds=(0, 1, 2, 3)))
    part = NamedRun(dataclasses.replace(MIXED, holdout_seeds=(2, 3)))
    runs = {"b4-tabpfn-thin": whole, "b4-tabpfn-thinb": part, "other": part}
    stand_in = {**FAST_PANEL, Model.TABPFN: build_hgb}
    assert list(models_of("b4-tabpfn-thinb", runs, stand_in)) == [*FAST_PANEL, Model.TABPFN]
    assert models_of("b4-tabpfn-thinb", runs, stand_in)[Model.TABPFN] is build_hgb
    assert models_of("b4-tabpfn-thin", runs, FAST_PANEL)[Model.TABPFN] is build_tabpfn
    assert Model.TABPFN not in models_of("e1", runs, stand_in)


def test_a_tabpfn_familys_run_without_fits_is_refused(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    code, _ = paneled(
        tmp_path, folder, store, experiment=MIXED, arms=MIXED_ARMS, models=TABPFN_PANEL
    )
    assert code == 2
    assert error(caplog) == "--fits is required: the models ['tabpfn'] run outside the lock"


def test_fits_for_a_run_without_a_classifier_outside_the_lock_is_refused(tmp_path, caplog):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    argv += ["--fits", str(tmp_path / "fits.jsonl"), "--data-dir", str(tmp_path / "data")]
    ctx = dataclasses.replace(rescorer(experiment=MIXED, arms=MIXED_ARMS), panel=TABPFN_PANEL)
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert error(caplog).startswith("--fits needs a model outside the lock")
    assert not (tmp_path / "fits.jsonl").exists()


def test_a_tabpfn_familys_run_on_battery_is_refused(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    monkeypatch.setattr(fit_log, "power", lambda: "battery")
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    argv += ["--fits", str(tmp_path / "fits.jsonl"), "--data-dir", str(tmp_path / "data")]
    ctx = dataclasses.replace(rescorer(experiment=MIXED, arms=MIXED_ARMS), panel=TABPFN_PANEL)
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    assert "battery" in error(caplog)
    assert not (tmp_path / "fits.jsonl").exists()


def fits_refusal(tmp_path: Path, caplog, folder: Path, store: Path, fits: Path) -> str:
    """The ERROR line `panel` logs for `--fits fits` of a TabPFN family's run, which exits 2."""
    argv = ["panel", "--folder", str(folder), "--rows", str(store)]
    argv += ["--fits", str(fits), "--data-dir", str(tmp_path / "data")]
    ctx = dataclasses.replace(rescorer(experiment=MIXED, arms=MIXED_ARMS), panel=TABPFN_PANEL)
    assert main(argv, context=ctx, out=io.StringIO()) == 2
    return error(caplog)


def test_a_tabpfn_familys_run_without_its_environment_is_refused_before_reading(
    tmp_path, caplog, monkeypatch
):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    (tmp_path / "bench" / "tabpfn" / ".venv" / "bin" / "python").unlink()
    monkeypatch.setattr(reader_commands, "read_folder", lambda _: pytest.fail("read the folder"))
    found = fits_refusal(tmp_path, caplog, folder, store, tmp_path / "fits.jsonl")
    assert found.startswith("tabpfn: no ")
    assert found.endswith("; run make tabpfn-env")
    assert not (tmp_path / "fits.jsonl").exists()


def test_fits_naming_the_rows_store_is_refused(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    found = fits_refusal(tmp_path, caplog, folder, store, store)
    assert found == f"--fits names the --rows store, {store}"


def test_an_existing_fits_file_is_refused(tmp_path, caplog, monkeypatch):
    folder, store = folder_and_store(tmp_path, caplog, MIXED, MIXED_ARMS)
    tabpfn_family(monkeypatch, tmp_path)
    fits = tmp_path / "fits.jsonl"
    fits.write_text("kept\n", encoding="utf-8")
    assert "fits.jsonl" in fits_refusal(tmp_path, caplog, folder, store, fits)
    assert fits.read_text(encoding="utf-8") == "kept\n"


def test_panel_admits_tabpfns_measures_under_check_7():
    def key(measure: Measure) -> tuple[int, str, str, str, str]:
        return (0, "none", Source.AUGMENTED.value, measure.value, "all")

    for measure in (
        Measure.RECALL_TABPFN,
        Measure.PRECISION_TABPFN,
        Measure.AUC_PR_TABPFN,
        Measure.AUC_ROC_TABPFN,
        Measure.BRIER_TABPFN,
        Measure.CALIBRATION_TABPFN,
    ):
        assert admitted(key(measure))
    assert set(panel_module.EXTRA.values()) == {(Model.TABPFN,)}
