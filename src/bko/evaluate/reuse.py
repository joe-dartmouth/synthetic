"""`panel --reuse`: copy a model's rows from an earlier reading whose inputs are equal.

A `panel` reading logs its `panel reading` line (`reading_line`): the digest of the `bko` code
(`bko.ontology.release_cache.code_digest`), the thread pin (`bko.evaluate.fit_memo.pin_digest`) and
each panel model's settings digest. `opened` reads such an earlier reading, its `scores.log`, its
`scores.csv`, the `rows` store it read and the run folder it rescored, and refuses one it cannot
trust. `Reuse.rows` then gives an arm's rows under one model from the source when every input of
the fit is equal, so `bko.evaluate.run_scores._arm_scores` makes no fit for it, and `Reuse.canary`
holds the regression, which is always fitted, to the source's rows for the same arm.

A copied row is the value a fit on equal inputs writes: the same code, thread pin, experiment
fields, holdout split, flagged cells, model settings and training frame
(`bko.evaluate.fit_memo.frame_digest`). The source's training frame is rebuilt from its store, so
no logged digest is trusted in its place. Each hit is a line of the `--reused` CSV, written once.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pandas as pd

from bko.baselines.records import Baseline, number, training_set, unit_weights
from bko.baselines.request import Method, Stratum
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.evaluate.classifier import BENCH_MODELS, Factory, Model
from bko.evaluate.data import Data
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM, Experiment
from bko.evaluate.fit_memo import frame_digest, pin_digest, settings_digest
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import RUNS
from bko.evaluate.prepare import fingerprint
from bko.evaluate.rows_read import Rows, bind, frame_of, read_rows
from bko.evaluate.run_folder import LINE, SCORES_LOG, SPLIT, Folder, keys, read_folder
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Score, parse, suffixed
from bko.evaluate.scores import Source as ScoreSource
from bko.evaluate.utility import undefined
from bko.ontology.release_cache import code_digest


logger = logging.getLogger("bko.evaluate")

EXCLUDED: Final = frozenset({PRIOR_SHIFT_ARM, str(Method.CLASS_WEIGHT)})
"""The arms whose rows are never copied: `prior-shift` shifts each fit by out-of-fold offsets and
`class-weight` reaches the model through its weights, neither of which a store holds."""

UNSTABLE: Final = "unstable"
"""The settings digest of a model a setting of which no text stands for; it never matches."""

SCORES_CSV: Final = "scores.csv"
REUSED_HEADER: Final = "holdout,arm,model,source,key\n"
"""The `--reused` CSV's header: one line per copied model's rows follows it."""

_READING: Final = re.compile(r"panel reading code=(\w+) pin=(\w+) settings=(\S*)")
_DONE: Final = re.compile(r"panel done holdouts=(\d+)")
_VERSIONS: Final = re.compile(r"versions commit=\S+ dirty=(\S+)")
_ROWS: Final = re.compile(r"panel rows=(.+) sha256=(\w+)")
_FOLDER: Final = re.compile(
    r"shared folder=(.+) role=folder log_sha256=(\w+) candidates_sha256=(\w+)"
)
_SCORES: Final = re.compile(r"scores rows=\d+ sha256=(\w+)")


def settings_of(model: Model, factory: Factory, frame: FrameSpec) -> str:
    """The first 12 hex digits of `model`'s settings digest, or `UNSTABLE`."""
    digest, unstable = settings_digest(model, factory, frame)
    return UNSTABLE if unstable is not None else digest[:12]


def reading_line(
    models: Sequence[Model], factory: Mapping[Model, Factory], frame: FrameSpec
) -> str:
    """The `panel reading` line: the code and thread pin digests, then each model's settings."""
    settings = ",".join(f"{model}:{settings_of(model, factory[model], frame)}" for model in models)
    code = code_digest(("bko",))
    return f"panel reading code={code} pin={pin_digest()} settings={settings}"


def model_measures(model: Model) -> frozenset[Measure]:
    """The augmented measures a fit of `model` writes, each base measure under `suffixed`.

    `Measure` holds the suffixed names too, which `suffixed` refuses, so a model's rows are
    found by this set and never by splitting a measure's name.
    """
    return frozenset(suffixed(m, model) for m, _ in undefined(calibration=True, roc=True))


def model_rows(scores: Sequence[Score], model: Model) -> tuple[Score, ...]:
    """The `AUGMENTED` rows of `scores` a fit of `model` writes, in their order."""
    measures = model_measures(model)
    return tuple(s for s in scores if s.source is ScoreSource.AUGMENTED and s.measure in measures)


@dataclass(frozen=True, slots=True)
class Source:
    """One earlier `panel` reading, verified once by `opened`.

    Attributes:
        run: The named run it read.
        experiment: That run's experiment.
        folder: The run folder it rescored.
        rows: The `rows` store it read.
        scores: Each holdout's and arm's `AUGMENTED` rows, in its `scores.csv` order.
        splits: Each holdout's `split` line.
        cells: Each holdout's flagged cells' fingerprint, its held-out row's.
        code: Its `panel reading` line's code digest.
        pin: Its thread pin digest.
        settings: Each model's settings digest, by the model's value.
    """

    run: str
    experiment: Experiment
    folder: Folder
    rows: Rows
    scores: Mapping[tuple[int, str], tuple[Score, ...]]
    splits: Mapping[int, str]
    cells: Mapping[int, float]
    code: str
    pin: str
    settings: Mapping[str, str]


def _one(
    messages: Sequence[str], pattern: re.Pattern[str], what: str, where: Path
) -> re.Match[str]:
    """The one distinct message `pattern` matches from its start.

    Raises:
        IdentityError: If none does, or two distinct ones do.
    """
    found = {m: match for m in messages if (match := pattern.match(m)) is not None}
    if len(found) != 1:
        msg = f"{where} holds {len(found)} distinct {what} lines, not 1"
        raise IdentityError(msg)
    return next(iter(found.values()))


def opened(  # ruff: ignore[too-many-locals]  (each check reads its own line)
    panel_folder: Path,
    store: Path,
    *,
    root: Path,
    data: Data,
    runs: Mapping[str, NamedRun] = RUNS,
) -> Source:
    """Read the `panel` reading in `panel_folder`, which read the store `store`, once verified.

    Its run folder is the one its `shared folder=` line names, read as `root` joined with that
    path's name, and the store must bind to it with `data`'s digest, this reading's, the one check
    that both readings read the same records.

    Raises:
        OSError: If a file cannot be read.
        IdentityError: If its log does not end `panel done holdouts=N`, N its run's holdout count;
            lacks its `panel reading` line; has no `versions` line reading `dirty=false`; names
            another store sha256 than `store`'s; names a folder whose log or candidates sha256
            differs from its line, or to which the store does not bind; or if its `scores.csv`
            sha256 is not its `scores` line's; or it names a run `runs` lacks.
        ScoresFormatError: If its `scores.csv` is not a scores CSV.
    """
    log = panel_folder / SCORES_LOG
    messages = [
        found["message"]
        for line in log.read_text(encoding="utf-8").splitlines()
        if (found := LINE.match(line)) is not None
    ]
    experiment_line = _one(messages, re.compile(r"experiment run="), "experiment", log)
    run = keys(experiment_line.string, f"{log}'s")["run"]
    if run not in runs:
        msg = f"{log} reads the run {run!r}, which is not a registered run"
        raise IdentityError(msg)
    experiment = runs[run].experiment
    done = _DONE.fullmatch(messages[-1]) if messages else None
    if done is None or int(done[1]) != len(experiment.holdout_seeds):
        msg = f"{log} does not end panel done holdouts={len(experiment.holdout_seeds)}"
        raise IdentityError(msg)
    reading = _one(messages, _READING, "panel reading", log)
    dirty = {m[1] for message in messages if (m := _VERSIONS.match(message)) is not None}
    if dirty != {"false"}:
        msg = f"{log}'s versions lines read dirty={sorted(dirty)}, not a clean tree"
        raise IdentityError(msg)
    rows = read_rows(store)
    logged_store = _one(messages, _ROWS, "panel rows", log)
    if logged_store[2] != rows.sha256:
        msg = f"{store}'s sha256 {rows.sha256} is not {log}'s panel rows line's {logged_store[2]}"
        raise IdentityError(msg)
    named = _one(messages, _FOLDER, "shared folder role=folder", log)
    folder = read_folder(root / Path(named[1]).name)
    theirs = (folder.log_sha256, folder.candidates_sha256 or "none")
    if theirs != (named[2], named[3]):
        msg = f"{folder.path}'s log and candidates sha256s {theirs} are not {log}'s"
        msg += f" {(named[2], named[3])}"
        raise IdentityError(msg)
    bind(rows, folder, data.frame, run=run, data=data.digest)
    raw = (panel_folder / SCORES_CSV).read_bytes()
    logged_scores = _one(messages, _SCORES, "scores", log)
    if hashlib.sha256(raw).hexdigest() != logged_scores[1]:
        msg = f"{panel_folder / SCORES_CSV}'s sha256 is not {log}'s scores line's"
        msg += f" {logged_scores[1]}"
        raise IdentityError(msg)
    scores: dict[tuple[int, str], list[Score]] = {}
    cells: dict[int, float] = {}
    for score in parse(raw.decode("utf-8")):
        if score.source is ScoreSource.AUGMENTED:
            scores.setdefault((score.holdout, score.arm), []).append(score)
        elif score.arm == HELD_OUT_ARM and score.measure is Measure.FLAGGED_FINGERPRINT:
            cells[score.holdout] = score.value
    splits = {int(m["seed"]): message for message in messages if (m := SPLIT.match(message))}
    settings = dict(item.split(":", 1) for item in reading[3].split(",") if item)
    return Source(
        run,
        experiment,
        folder,
        rows,
        MappingProxyType({key: tuple(found) for key, found in scores.items()}),
        MappingProxyType(splits),
        MappingProxyType(cells),
        reading[1],
        reading[2],
        MappingProxyType(settings),
    )


def _fields(experiment: Experiment) -> tuple[object, ...]:
    """The experiment's fields a copied row's fit reads, and whether ROC AUC is written.

    Both readings are `panel` readings, which always write the calibration measures.
    """
    return (
        experiment.removal,
        experiment.training_fraction,
        experiment.synthetic_share,
        experiment.cutoff,
        experiment.flagged_cell is not None,
    )


def _same(ours: float, theirs: float) -> bool:
    """Whether two score values are equal, NaN equal to NaN."""
    return ours == theirs or (math.isnan(ours) and math.isnan(theirs))


class Reuse:
    """The rows `panel --reuse` copies from a `Source`, holdout by holdout."""

    def __init__(
        self, source: Source, experiment: Experiment, frame: FrameSpec, *, sink: Path
    ) -> None:
        """Copy from `source` into this reading of `experiment` at `frame`, listing hits in `sink`.

        Raises:
            FileExistsError: If `sink` exists; it is created with `O_EXCL`.
        """
        self._source = source
        self._experiment = experiment
        self._frame = frame
        self._sink = sink
        self._code = code_digest(("bko",))
        self._pin = pin_digest()
        self._seed = -1
        self._split = ""
        self._cells: tuple[float, tuple[int, ...]] = (math.nan, ())
        self._kept = pd.DataFrame()
        self._theirs: dict[str, str] = {}
        self._ours: tuple[pd.DataFrame, str] | None = None
        self._canary: dict[str, bool] = {}
        descriptor = os.open(sink, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(REUSED_HEADER)

    def holdout(
        self, seed: int, *, split: str, cells: Sequence[Stratum], kept: pd.DataFrame
    ) -> None:
        """Start holdout `seed`: its `split` line, flagged `cells` and the real rows `kept`."""
        self._seed, self._split, self._kept = seed, split, kept
        self._cells = (fingerprint(cells), self._frame.edges)
        self._theirs, self._ours, self._canary = {}, None, {}

    def rows(
        self, arm: str, model: Model, *, training: pd.DataFrame, settings: str
    ) -> tuple[Score, ...] | None:
        """The source's rows of `arm` under `model`, or None after logging the first difference.

        The checks run in order: `decontaminate`, `arm`, `model`, `code`, `pin`, `experiment`,
        `holdout`, `split`, `cells`, `settings`, `training`. A hit appends its line to the sink
        and logs `panel reused holdout=%d arm=%s model=%s source=%s key=%.12s`; a miss logs
        `panel computed holdout=%d arm=%s model=%s differs=%s`. For the regression, which is never
        copied, it records whether every check but `model` passed, which `canary` reads.

        Raises:
            IdentityError: As `frame_of`, if the source's stored fill is not its `arm` line's.
        """
        before = self._before(arm)
        modelled = before or self._model(model)
        # The regression reads every later check for `canary`; another model stops at the first.
        stop = before or (modelled and model is not Model.LR)
        after = None if stop else self._after(arm, model, training, settings)
        if model is Model.LR:
            self._canary[arm] = before is None and after is None
        differs = modelled or after
        seed = self._seed
        if differs is not None:
            logger.info(
                "panel computed holdout=%d arm=%s model=%s differs=%s", seed, arm, model, differs
            )
            return None
        key = self._ours[1] if self._ours is not None else ""
        name = self._source.folder.path.name
        with self._sink.open("a", encoding="utf-8") as handle:
            handle.write(f"{seed},{arm},{model},{name},{key}\n")
        logger.info(
            "panel reused holdout=%d arm=%s model=%s source=%s key=%.12s",
            seed,
            arm,
            model,
            name,
            key,
        )
        return self._model_rows(arm, model)

    def canary(self, arm: str, computed: Sequence[Score]) -> None:
        """Hold the regression's `computed` rows of `arm` to the source's, when they are comparable.

        They are when `rows` found every input of the arm's regression fit equal but the model.

        Raises:
            IdentityError: If a value, measure or scope differs, naming the holdout, the arm and
                the first differing measure.
        """
        if not self._canary.pop(arm, False):
            return
        ours = model_rows(computed, Model.LR)
        theirs = self._model_rows(arm, Model.LR)
        for index in range(max(len(ours), len(theirs))):
            mine = ours[index] if index < len(ours) else None
            other = theirs[index] if index < len(theirs) else None
            if (
                mine is not None
                and other is not None
                and (mine.measure, mine.scope) == (other.measure, other.scope)
                and _same(mine.value, other.value)
            ):
                continue
            measure = mine.measure if mine is not None else other.measure if other else ""
            msg = f"holdout {self._seed}'s {arm} arm: the regression's {measure} differs from"
            msg += f" the source reading of {self._source.folder.path}: {mine} against {other}"
            raise IdentityError(msg)

    def _model_rows(self, arm: str, model: Model) -> tuple[Score, ...]:
        """The source's rows of `arm` at this holdout whose measure a fit of `model` writes."""
        return model_rows(self._source.scores.get((self._seed, arm), ()), model)

    def _before(self, arm: str) -> str | None:
        """`decontaminate` or `arm` when that check fails, else None."""
        if self._experiment.decontaminate or self._source.experiment.decontaminate:
            return "decontaminate"
        if arm in EXCLUDED or arm not in self._source.experiment.arms:
            return "arm"
        return None

    def _model(self, model: Model) -> str | None:
        """`model` for the regression, a model outside the lock or one the source lacks."""
        if model is Model.LR or model in BENCH_MODELS or str(model) not in self._source.settings:
            return "model"
        return None

    def _after(self, arm: str, model: Model, training: pd.DataFrame, settings: str) -> str | None:
        """The first check after `model` that fails, else None; each is read only when reached."""
        source, seed = self._source, self._seed
        checks: tuple[tuple[str, Callable[[], bool]], ...] = (
            ("code", lambda: self._code != source.code),
            ("pin", lambda: self._pin != source.pin),
            ("experiment", lambda: _fields(self._experiment) != _fields(source.experiment)),
            ("holdout", lambda: seed not in source.splits),
            ("split", lambda: self._split != source.splits[seed]),
            ("cells", lambda: self._cells != (source.cells.get(seed), self._frame.edges)),
            (
                "settings",
                lambda: settings == UNSTABLE or settings != source.settings.get(str(model)),
            ),
            ("training", lambda: self._digest(training) != self._rebuilt(arm)),
        )
        return next((name for name, fails in checks if fails()), None)

    def _columns(self) -> list[str]:
        frame = self._frame
        return [*frame.features, frame.label, SAMPLE_WEIGHT]

    def _digest(self, training: pd.DataFrame) -> str:
        """`training`'s digest, kept for the last frame asked, so an arm's models hash it once."""
        if self._ours is None or self._ours[0] is not training:
            self._ours = (training, frame_digest(training, self._columns()))
        return self._ours[1]

    def _rebuilt(self, arm: str) -> str:
        """The digest of the source arm's training frame, rebuilt from its store at this holdout.

        Raises:
            IdentityError: As `frame_of`, or if the store or the folder lacks the fill.
        """
        if arm not in self._theirs:
            source, key = self._source, (self._seed, arm)
            line, logged = source.rows.lines.get(key), source.folder.arms.get(key)
            if line is None or logged is None:
                msg = f"the source reading's store and folder hold no fill for {key}"
                raise IdentityError(msg)
            # `number` gives an empty fill the index a drawn one has, so `training_set` concatenates
            # it as the harness does.
            added = number(frame_of(line, arm_line=logged, frame=self._frame))
            baseline = Baseline(added, unit_weights(self._kept), {})
            training = training_set(self._kept, baseline, frame=self._frame)
            self._theirs[arm] = frame_digest(training, self._columns())
        return self._theirs[arm]
