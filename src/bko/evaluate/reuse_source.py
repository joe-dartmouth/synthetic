"""`panel --reuse`'s source: an earlier `panel` reading, read and verified once by `opened`.

`opened` reads the reading's `scores.log`, its `scores.csv`, the `rows` store it read and the run
folder it rescored, and refuses one it cannot trust. The checks guard against accidental damage
and stale sources, not against tampering by someone who can write to the runs root: each sha256
it holds a file to is one the source's own log records (ADR `research/cross-run-reuse`).
`bko.evaluate.reuse.Reuse` then copies rows from the `Source` it returns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from bko.evaluate.data import Data
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import Experiment
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import RUNS
from bko.evaluate.privacy_stores import _child
from bko.evaluate.rows_read import Rows, bind, read_rows
from bko.evaluate.run_folder import (
    _SCORES,
    LINE,
    SCORES_LOG,
    SPLIT,
    Folder,
    _put,
    keys,
    read_folder,
)
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Score, decoded, parse
from bko.evaluate.scores import Source as ScoreSource


logger = logging.getLogger("bko.evaluate")

UNSTABLE: Final = "unstable"
"""The settings digest of a model a setting of which no text stands for; it never matches."""

SCORES_CSV: Final = "scores.csv"

_EXPERIMENT: Final = re.compile(r"experiment run=")
_READING: Final = re.compile(r"panel reading code=(\w+) pin=(\w+) settings=(\S*)")
_SETTING: Final = re.compile(rf"([a-z0-9]+):([0-9a-f]{{12}}|{UNSTABLE})")
_DONE: Final = re.compile(r"panel done holdouts=(\d+)")
_VERSIONS: Final = re.compile(r"versions commit=\S+ dirty=(\S+) (.*)")
_ROWS: Final = re.compile(r"panel rows=(.+) sha256=(\w+)")
_FOLDER: Final = re.compile(
    r"shared folder=(.+) role=folder log_sha256=(\w+) candidates_sha256=(\w+)"
)


def same(ours: float, theirs: float) -> bool:
    """Whether two score values are equal, NaN equal to NaN."""
    return ours == theirs or (math.isnan(ours) and math.isnan(theirs))


@dataclass(frozen=True, slots=True)
class Source:
    """One earlier `panel` reading, verified once by `opened`.

    Attributes:
        panel: The reading's folder, which holds its `scores.log` and `scores.csv`.
        run: The named run it read.
        experiment: That run's experiment.
        folder: The run folder it rescored.
        rows: The `rows` store it read.
        scores_sha256: Its `scores.csv`'s sha256.
        scores: Each holdout's and arm's `AUGMENTED` rows, in its `scores.csv` order.
        splits: Each holdout's `split` line.
        cells: Each holdout's flagged cells' fingerprint, its held-out row's in `scores.csv`.
        code: Its `panel reading` line's code digest.
        pin: Its thread pin digest.
        versions: Its `versions` line's Python, platform and library versions.
        settings: Each model's settings digest, by the model's value.
    """

    panel: Path
    run: str
    experiment: Experiment
    folder: Folder
    rows: Rows
    scores_sha256: str
    scores: Mapping[tuple[int, str], tuple[Score, ...]]
    splits: Mapping[int, str]
    cells: Mapping[int, float]
    code: str
    pin: str
    versions: Mapping[str, str]
    settings: Mapping[str, str]


def _one(
    messages: Sequence[str], pattern: re.Pattern[str], label: str, where: Path
) -> re.Match[str]:
    """The one distinct message `pattern` matches from its start; `label` names the line.

    Raises:
        IdentityError: If none does, or two distinct ones do, naming `label` and `pattern`.
    """
    found = {m: match for m in messages if (match := pattern.match(m)) is not None}
    if len(found) != 1:
        msg = f"{where} holds {len(found)} distinct {label} lines, not 1"
        msg += f" (pattern {pattern.pattern!r})"
        raise IdentityError(msg)
    return next(iter(found.values()))


def _settings(listed: str, where: Path) -> dict[str, str]:
    """A `panel reading` line's `settings=` items, by model.

    Raises:
        IdentityError: If an item is not `<model>:<12 hex digits>` or `<model>:unstable`.
    """
    found: dict[str, str] = {}
    for item in listed.split(","):
        match = _SETTING.fullmatch(item)
        if match is None:
            msg = f"{where}'s panel reading line holds the settings item {item!r}, not"
            msg += f" <model>:<12 hex digits> or <model>:{UNSTABLE}"
            raise IdentityError(msg)
        found[match[1]] = match[2]
    return found


def _versions(messages: Sequence[str], where: Path) -> dict[str, str]:
    """The `versions` line's Python, platform and library versions, once its tree reads clean.

    Raises:
        IdentityError: If a `versions` line reads other than `dirty=false`, there is not one
            distinct `versions` line, or its versions are not a JSON object of strings.
    """
    dirty = {m[1] for message in messages if (m := _VERSIONS.match(message)) is not None}
    if dirty != {"false"}:
        msg = f"{where}'s versions lines read dirty={sorted(dirty)}, not a clean tree"
        raise IdentityError(msg)
    text = _one(messages, _VERSIONS, "versions", where)[2]
    try:
        found = json.loads(text)
    except json.JSONDecodeError as exc:
        msg = f"{where}'s versions line holds {text!r}, not JSON: {exc}"
        raise IdentityError(msg) from exc
    if not isinstance(found, dict) or not all(isinstance(v, str) for v in found.values()):
        msg = f"{where}'s versions line holds {text!r}, not an object of strings"
        raise IdentityError(msg)
    return found


def _folder(messages: Sequence[str], log: Path, root: Path) -> Folder:
    """The run folder the `shared folder=` line names, read under `root` by the path's name.

    Raises:
        IdentityError: If there is not one such line, its name is not a direct child of `root`,
            or the folder's log or candidates sha256 differs from the line's.
    """
    named = _one(messages, _FOLDER, "shared folder role=folder", log)
    name = Path(named[1]).name
    if not _child(root, name):
        msg = f"{log} names the folder {named[1]!r}, whose name is not a folder directly under"
        msg += f" {root}"
        raise IdentityError(msg)
    folder = read_folder(root / name)
    theirs = (folder.log_sha256, folder.candidates_sha256 or "none")
    if theirs != (named[2], named[3]):
        msg = f"{folder.path}'s log and candidates sha256s {theirs} are not {log}'s"
        msg += f" {(named[2], named[3])}"
        raise IdentityError(msg)
    return folder


def _scores(
    raw: bytes,
) -> tuple[dict[tuple[int, str], tuple[Score, ...]], dict[int, float]]:
    """A scores CSV's `AUGMENTED` rows by holdout and arm, and each holdout's flagged fingerprint.

    Raises:
        ScoresFormatError: If `raw` is not a scores CSV.
    """
    scores: dict[tuple[int, str], list[Score]] = {}
    cells: dict[int, float] = {}
    for score in parse(decoded(raw)):
        if score.source is ScoreSource.AUGMENTED:
            scores.setdefault((score.holdout, score.arm), []).append(score)
        elif score.arm == HELD_OUT_ARM and score.measure is Measure.FLAGGED_FINGERPRINT:
            cells[score.holdout] = score.value
    return {key: tuple(held) for key, held in scores.items()}, cells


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
    that both readings read the same records. It logs
    `panel reuse source=%s scores_sha256=%s rows_sha256=%s folder=%s` once verified.

    Raises:
        OSError: If a file cannot be read.
        IdentityError: If its log does not end `panel done holdouts=N`, N its run's holdout count;
            lacks one distinct `experiment`, `panel reading`, `versions`, `panel rows`,
            `shared folder` or `scores` line; holds a malformed settings item; has a `versions`
            line reading other than `dirty=false`; names another store sha256 than `store`'s;
            names a folder that is not a direct child of `root`, whose log or candidates sha256
            differs from its line, or to which the store does not bind; logs two different
            `split` lines for one holdout; or if its `scores.csv` sha256 is not its `scores`
            line's; or it names a run `runs` lacks.
        ScoresFormatError: If its `scores.csv` is not a scores CSV.
    """
    log = panel_folder / SCORES_LOG
    messages = [
        found["message"]
        for line in log.read_text(encoding="utf-8").splitlines()
        if (found := LINE.match(line)) is not None
    ]
    run = keys(_one(messages, _EXPERIMENT, "experiment", log).string, f"{log}'s")["run"]
    if run not in runs:
        msg = f"{log} reads the run {run!r}, which is not a registered run"
        raise IdentityError(msg)
    experiment = runs[run].experiment
    done = _DONE.fullmatch(messages[-1]) if messages else None
    if done is None or int(done[1]) != len(experiment.holdout_seeds):
        last = f"its last message is {messages[-1]!r}" if messages else "it holds no message"
        msg = f"{log} does not end panel done holdouts={len(experiment.holdout_seeds)}; {last}"
        raise IdentityError(msg)
    reading = _one(messages, _READING, "panel reading", log)
    settings = _settings(reading[3], log)
    installed = _versions(messages, log)
    rows = read_rows(store)
    logged_store = _one(messages, _ROWS, "panel rows", log)
    if logged_store[2] != rows.sha256:
        msg = f"{store}'s sha256 {rows.sha256} is not {log}'s panel rows line's {logged_store[2]}"
        raise IdentityError(msg)
    folder = _folder(messages, log, root)
    bind(rows, folder, data.frame, run=run, data=data.digest)
    raw = (panel_folder / SCORES_CSV).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    logged_scores = _one(messages, _SCORES, "scores", log)["sha256"]
    if sha != logged_scores:
        msg = f"{panel_folder / SCORES_CSV}'s sha256 is not {log}'s scores line's {logged_scores}"
        raise IdentityError(msg)
    scores, cells = _scores(raw)
    splits: dict[int, str] = {}
    for message in messages:
        if (found := SPLIT.match(message)) is not None:
            _put(splits, int(found["seed"]), message, panel_folder)
    logger.info(
        "panel reuse source=%s scores_sha256=%s rows_sha256=%s folder=%s",
        panel_folder,
        sha,
        rows.sha256,
        folder.path,
    )
    return Source(
        panel_folder,
        run,
        experiment,
        folder,
        rows,
        sha,
        MappingProxyType(scores),
        MappingProxyType(splits),
        MappingProxyType(cells),
        reading[1],
        reading[2],
        MappingProxyType(installed),
        MappingProxyType(settings),
    )
