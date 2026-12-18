"""`panel --reuse`: copy a model's rows from an earlier reading whose inputs are equal.

A `panel` reading logs its `panel reading` line (`reading_line`): the digest of the `bko` code
(`bko.ontology.release_cache.code_digest`), the thread pin (`bko.evaluate.fit_memo.pin_digest`) and
each panel model's settings digest (`model_settings`). `bko.evaluate.reuse_source.opened` reads
such an earlier reading and refuses one it cannot trust. `Reuse.rows` then gives an arm's rows
under one model from the source when every input of the fit is equal, so
`bko.evaluate.run_scores._arm_scores` makes no fit for it, and `Reuse.canary` holds the
regression, which is always fitted, to the source's rows for the same arm.

A copied row is the value a fit on equal inputs writes: the same code, thread pin, library
versions, experiment fields, holdout split, flagged cells, model settings and training frame
(`bko.evaluate.fit_memo.frame_digest`). The source's training frame is rebuilt from its store, so
no logged digest is trusted in its place. The hits are held in memory and written to the
`--reused` CSV once, by `Reuse.write`, after the last holdout passes every check.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple

import pandas as pd

from bko.baselines.records import Baseline, number, training_set, unit_weights
from bko.baselines.request import Method, Stratum
from bko.core.versions import versions
from bko.datasets.frames import FrameSpec
from bko.evaluate.classifier import BENCH_MODELS, Factory, Model
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM, Experiment
from bko.evaluate.fit_memo import frame_digest, pin_digest, settings_digest, training_columns
from bko.evaluate.prepare import fingerprint
from bko.evaluate.reuse_source import UNSTABLE, Source, same
from bko.evaluate.rows_read import frame_of
from bko.evaluate.scores import Measure, Score, suffixed
from bko.evaluate.scores import Source as ScoreSource
from bko.evaluate.utility import undefined
from bko.ontology.release_cache import code_digest


logger = logging.getLogger("bko.evaluate")

EXCLUDED: Final = frozenset({PRIOR_SHIFT_ARM, str(Method.CLASS_WEIGHT)})
"""The arms whose rows are never copied: `prior-shift` shifts each fit by out-of-fold offsets and
`class-weight` reaches the model through its weights, neither of which a store holds."""

REUSED_COLUMNS: Final = ("holdout", "arm", "model", "source", "key")
"""The `--reused` CSV's columns: one line per copied model's rows follows its header."""

REUSED_HEADER: Final = ",".join(REUSED_COLUMNS) + "\n"


class ReuseFiles(NamedTuple):
    """`panel --reuse`'s three paths.

    Attributes:
        reading: The earlier `panel` reading's folder (`--reuse`).
        rows: The `rows` store it read (`--reuse-rows`).
        sink: The `--reused` CSV to create.
    """

    reading: Path
    rows: Path
    sink: Path


def model_settings(models: Mapping[Model, Factory], frame: FrameSpec) -> dict[Model, str]:
    """Each model's settings digest's first 12 hex digits, or `UNSTABLE`, computed once.

    A model whose settings no text stands for logs `panel unstable model=%s param=%s` once, the
    param the first such setting.
    """
    found: dict[Model, str] = {}
    for model, factory in models.items():
        digest, unstable = settings_digest(model, factory, frame)
        if unstable is not None:
            logger.info("panel unstable model=%s param=%s", model, unstable)
        found[model] = UNSTABLE if unstable is not None else digest[:12]
    return found


def reading_line(settings: Mapping[Model, str]) -> str:
    """The `panel reading` line: the code and thread pin digests, then each model's `settings`."""
    listed = ",".join(f"{model}:{digest}" for model, digest in settings.items())
    return f"panel reading code={code_digest(('bko',))} pin={pin_digest()} settings={listed}"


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


type _Check = tuple[str, Callable[[], object], Callable[[], object]]
"""A check's name, then the reading's value and the source's, each read only when reached."""


class Reuse:
    """The rows `panel --reuse` copies from a `Source`, holdout by holdout."""

    def __init__(
        self,
        source: Source,
        experiment: Experiment,
        frame: FrameSpec,
        *,
        settings: Mapping[Model, str],
        sink: Path,
    ) -> None:
        """Copy from `source` into this reading of `experiment` at `frame`, listing hits in `sink`.

        `settings` is each panel model's `model_settings` value. `sink` is created by `write`.

        Raises:
            FileExistsError: If `sink` exists.
        """
        if sink.exists():
            msg = f"the reused file {sink} exists"
            raise FileExistsError(msg)
        self._source, self._experiment, self._frame = source, experiment, frame
        self._settings = dict(settings)
        self._sink = sink
        self._code = code_digest(("bko",))
        self._pin = pin_digest()
        self._versions = versions()
        self._seed = -1
        self._split = ""
        self._cells = 0.0
        self._kept = pd.DataFrame()
        self._theirs: dict[str, str] = {}
        self._ours: tuple[pd.DataFrame, str] | None = None
        self._canary: dict[str, bool] = {}
        self._hits: list[tuple[int, str, str, str, str]] = []
        self.computed = 0
        """The models asked of the source and fitted."""

    @property
    def reused(self) -> int:
        """The copied models' row sets."""
        return len(self._hits)

    def holdout(
        self, seed: int, *, split: str, cells: Sequence[Stratum], kept: pd.DataFrame
    ) -> None:
        """Start holdout `seed`: its `split` line, flagged `cells` and the real rows `kept`."""
        self._seed, self._split, self._kept = seed, split, kept
        self._cells = fingerprint(cells)
        self._theirs, self._ours, self._canary = {}, None, {}

    def rows(self, arm: str, model: Model, *, training: pd.DataFrame) -> tuple[Score, ...] | None:
        """The source's rows of `arm` under `model`, or None after logging the first difference.

        The checks run in order: `decontaminate`, `arm`, then `model` for the regression,
        `bench` for a model outside the lock or `model-absent` for one the source lacks, then
        `code`, `pin`, `versions`, `experiment`, `holdout`, `split`, `cells`, `settings`,
        `training`. A hit is held for `write` and logs
        `panel reused holdout=%d arm=%s model=%s source=%s key=%.12s`; a miss logs
        `panel computed holdout=%d arm=%s model=%s differs=%s`, after a DEBUG
        `panel differs ... check=%s ours=%s theirs=%s` line for a check from `code` on. The
        regression, never copied, reads every later check for `canary` and its line ends
        ` canary=yes|no`: whether every check but `model` passed.

        Raises:
            IdentityError: As `frame_of`, if the source's stored fill is not its `arm` line's.
        """
        if model is Model.LR:
            before = self._before(arm)
            canary = before is None and self._after(arm, model, training) is None
            self._canary[arm] = canary
            self._missed(arm, model, before or "model", f" canary={'yes' if canary else 'no'}")
            return None
        differs = self._before(arm) or self._model(model) or self._after(arm, model, training)
        if differs is not None:
            self._missed(arm, model, differs, "")
            return None
        key, name = self._digest(training), self._source.panel.name
        self._hits.append((self._seed, arm, str(model), name, key))
        logger.info(
            "panel reused holdout=%d arm=%s model=%s source=%s key=%.12s",
            self._seed,
            arm,
            model,
            name,
            key,
        )
        return self._model_rows(arm, model)

    def canary(self, arm: str, computed: Sequence[Score]) -> None:
        """Hold the regression's `computed` rows of `arm` to the source's, when they are comparable.

        They are when `rows` found every input of the arm's regression fit equal but the model.
        A comparison logs `panel canary holdout=%d arm=%s rows=%d`, the rows compared.

        Raises:
            IdentityError: If a value, measure or scope differs, naming the holdout, the arm and
                the first differing measure, or if no regression row is compared while the
                source holds rows for the arm.
        """
        if not self._canary.pop(arm, False):
            return
        ours = model_rows(computed, Model.LR)
        theirs = self._model_rows(arm, Model.LR)
        where = f"holdout {self._seed}'s {arm} arm"
        if not ours and not theirs and self._source.scores.get((self._seed, arm)):
            msg = f"{where}: no regression row to compare, though the source reading of"
            msg += f" {self._source.panel} holds rows for it"
            raise IdentityError(msg)
        for index in range(max(len(ours), len(theirs))):
            mine = ours[index] if index < len(ours) else None
            other = theirs[index] if index < len(theirs) else None
            if (
                mine is not None
                and other is not None
                and (mine.measure, mine.scope) == (other.measure, other.scope)
                and same(mine.value, other.value)
            ):
                continue
            measure = mine.measure if mine is not None else other.measure if other else ""
            msg = f"{where}: the regression's {measure} differs from the source reading of"
            msg += f" {self._source.panel}: {mine} against {other}"
            raise IdentityError(msg)
        logger.info("panel canary holdout=%d arm=%s rows=%d", self._seed, arm, len(ours))

    def write(self) -> int:
        """Write the held hits to the sink, created `O_EXCL` and mode 0600, synced; return them.

        Raises:
            FileExistsError: If the sink exists by now.
            OSError: If it cannot be created or written; the file is closed first.
        """
        descriptor = os.open(self._sink, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(REUSED_COLUMNS)
            writer.writerows(self._hits)
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(self._sink.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return len(self._hits)

    def _missed(self, arm: str, model: Model, differs: str, tail: str) -> None:
        """Log the `panel computed` line of a model asked and fitted, ending `tail`."""
        self.computed += 1
        logger.info(
            "panel computed holdout=%d arm=%s model=%s differs=%s%s",
            self._seed,
            arm,
            model,
            differs,
            tail,
        )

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
        """`bench` for a model outside the lock, `model-absent` for one the source lacks."""
        if model in BENCH_MODELS:
            return "bench"
        if str(model) not in self._source.settings:
            return "model-absent"
        return None

    def _after(self, arm: str, model: Model, training: pd.DataFrame) -> str | None:
        """The first check after `model` that fails, else None, logging both values at DEBUG.

        A model whose settings are `UNSTABLE` fails `settings` whatever the source holds.
        """
        source, seed = self._source, self._seed
        checks: tuple[_Check, ...] = (
            ("code", lambda: self._code, lambda: source.code),
            ("pin", lambda: self._pin, lambda: source.pin),
            ("versions", lambda: self._versions, lambda: dict(source.versions)),
            ("experiment", lambda: _fields(self._experiment), lambda: _fields(source.experiment)),
            ("holdout", lambda: seed, lambda: seed if seed in source.splits else None),
            ("split", lambda: self._split, lambda: source.splits[seed]),
            ("cells", lambda: self._cells, lambda: source.cells.get(seed)),
            ("settings", lambda: self._settings.get(model), lambda: source.settings.get(model)),
            ("training", lambda: self._digest(training), lambda: self._rebuilt(arm)),
        )
        for name, ours, theirs in checks:
            mine, other = ours(), theirs()
            if mine != other or mine == UNSTABLE:
                logger.debug(
                    "panel differs holdout=%d arm=%s model=%s check=%s ours=%s theirs=%s",
                    seed,
                    arm,
                    model,
                    name,
                    mine,
                    other,
                )
                return name
        return None

    def _digest(self, training: pd.DataFrame) -> str:
        """`training`'s digest, kept for the last frame asked, so an arm's models hash it once."""
        if self._ours is None or self._ours[0] is not training:
            self._ours = (training, frame_digest(training, training_columns(self._frame)))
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
            self._theirs[arm] = frame_digest(training, training_columns(self._frame))
        return self._theirs[arm]
