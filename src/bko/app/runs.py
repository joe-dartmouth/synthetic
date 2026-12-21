"""Run folders: one directory per run of record under `runs/`, each artifact under a role name.

`docs/DEVELOPMENT.md` (Runs) holds the commands that write them and mirrors `ROLES`; ADR
`tooling/run-folders` records the layout.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from bko.datasets.run_folders import RUN_ID


ROLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "calls.jsonl": "the call log of a run that calls the Messages API",
        "scores.csv": "`python -m bko.evaluate score`'s stdout",
        "scores.log": "its stderr",
        "merge.log": "`python -m bko.evaluate merge`'s stderr; its stdout is `scores.csv`",
        "server.log": "the local model server's output, written by the operator's serve command",
        "holdout-candidates.jsonl": "every candidate a run's BKO arms generated, per holdout",
        "fills.jsonl": "`python -m bko.evaluate score --fills`'s kept fills, per holdout",
        "fits.jsonl": (
            "`python -m bko.evaluate score --fits`'s provenance line per comparator fit,"
            " finished or failed; in a `-panel` folder, `panel --fits`'s per `tabpfn` fit"
        ),
        "rows.jsonl": "`python -m bko.evaluate rows`'s store of every fill, per holdout",
        "reused.csv": (
            "`python -m bko.evaluate panel --reused`'s list of the rows copied from an earlier"
            " `panel` reading"
        ),
        "launch.log": "`python -m bko.evaluate launch`'s record of the power reading and command",
        "rehearsal": "`python -m bko.evaluate launch --rehearse`'s directory of the run's roles",
        "criteria.csv": "`python -m bko.evaluate compare`'s stdout",
        "criteria.log": "its stderr",
        "paired.csv": "`python -m bko.evaluate paired`'s stdout",
        "paired.log": "its stderr",
        "likelihood.csv": "`python -m bko.evaluate likelihood`'s stdout",
        "likelihood.log": "its stderr",
        "privacy.csv": "`python -m bko.evaluate privacy`'s stdout",
        "privacy.log": "its stderr",
        "truth.csv": "`python -m bko.evaluate truth`'s stdout",
        "truth.log": "its stderr",
        "representativeness.csv": "`python -m bko.evaluate representativeness`'s stdout",
        "representativeness.log": "its stderr",
        "syntheval.csv": "`python -m bko.evaluate syntheval`'s stdout",
        "syntheval.log": "its stderr",
        "sdnist.csv": "`python -m bko.evaluate sdnist`'s stdout",
        "sdnist.log": "its stderr",
        "trace.jsonl": "`python -m bko.evaluate trace`'s stdout",
        "trace.log": "its stderr",
        "attribution.csv": "`python -m bko.evaluate attribution`'s stdout",
        "attribution.log": "its stderr",
        "accuracy.csv": "`python -m bko.evaluate accuracy`'s stdout",
        "accuracy.log": "its stderr",
        "means.csv": "`python -m bko.evaluate means`'s stdout",
        "means.log": "its stderr",
        "widening.csv": "`python -m bko.evaluate widening`'s stdout",
        "widening.log": "its stderr",
        "candidates.jsonl": "`python -m bko.generate`'s stdout",
        "candidates.log": "its stderr",
        "draws.jsonl": "`python -m bko.generate direct`'s draw log",
        "closure.csv": "`python -m bko.fusion`'s stdout",
        "closure.log": "its stderr",
        "gaps-uci.csv": "`python -m bko.gaps uci`'s stdout",
        "gaps-uci.log": "its stderr",
        "gaps-synthea.csv": "`python -m bko.gaps synthea`'s stdout",
        "gaps-synthea.log": "its stderr",
        "gaps-support2.csv": "`python -m bko.gaps support2`'s stdout",
        "gaps-support2.log": "its stderr",
        "gaps-acs.csv": "`python -m bko.gaps acs`'s stdout",
        "gaps-acs.log": "its stderr",
        "gaps-nhanes.csv": "`python -m bko.gaps nhanes`'s stdout",
        "gaps-nhanes.log": "its stderr",
        "gaps-nhamcs.csv": "`python -m bko.gaps nhamcs`'s stdout",
        "gaps-nhamcs.log": "its stderr",
        "gaps-physionet2012.csv": "`python -m bko.gaps physionet2012`'s stdout",
        "gaps-physionet2012.log": "its stderr",
        "gaps-nvd.csv": "`python -m bko.gaps nvd`'s stdout",
        "gaps-nvd.log": "its stderr",
        "gaps-vcdb.csv": "`python -m bko.gaps vcdb`'s stdout",
        "gaps-vcdb.log": "its stderr",
        "first-flag.csv": "`python -m bko.gaps first-flag`'s stdout",
        "first-flag.log": "its stderr",
        "contradictions.csv": "`python -m bko.evaluate contradictions`'s stdout",
        "contradictions.log": "its stderr",
        "reproduction.csv": "`python -m bko.ontology reproduce`'s stdout",
        "reproduction.log": "its stderr",
        "hierarchy.csv": "`python -m bko.ontology elk`'s stdout",
        "hierarchy.log": "its stderr",
        "training.csv": "the augmented training set of an app fill",
        "pytest": "a `live` test's `--basetemp` directory",
        "slm-probabilities.csv": "`python -m bko.slm score`'s stdout",
        "slm.log": "`python -m bko.slm train` or `score`'s stderr",
    }
)
"""Each artifact's name in a run folder, in reading order, and what writes it."""

PER_ARM: Final[Mapping[str, str]] = MappingProxyType(
    {
        "criteria-<arm>.csv": "`python -m bko.evaluate compare --candidate <arm>`'s stdout",
        "criteria-<arm>.log": "its stderr",
    }
)
"""The per-arm `compare` tables a judged folder holds, one pair per candidate arm."""

_PER_ARM: Final = re.compile(r"criteria-[a-z0-9]+(?:-[a-z0-9]+)*\.(?:csv|log)")
"""A name `PER_ARM` gives, its `<arm>` an arm's name."""

DIRECTORIES: Final = frozenset({"rehearsal", "pytest"})
"""The roles that are directories; every other role is a regular file."""

TAIL: Final = 1 << 16
"""Bytes read from a call log's end to find its `end` line; paid logs run to hundreds of MB."""


@dataclass(frozen=True, slots=True)
class Run:
    """One run folder.

    Attributes:
        name: The folder's name, a run id.
        entry: The register entry it belongs to (`e1`, `c1`, ...), or `app` for a demo fill.
        folder: The folder.
        roles: Each role the folder holds, in `ROLES` order.
    """

    name: str
    entry: str
    folder: Path
    roles: Mapping[str, Path]


def discover(root: Path) -> tuple[Run, ...]:
    """The run folders under `root`, by name; none when `root` does not exist.

    A directory whose name is not a run id, a file whose name is not a role or a `PER_ARM` name,
    and a symbolic link are skipped; `PER_ARM` names follow the roles, by name. Names sort by
    their numbers, so `e1-10` follows `e1-9`.
    """
    if not root.is_dir():
        return ()
    found = []
    for folder in sorted(root.iterdir(), key=_natural):
        match = RUN_ID.fullmatch(folder.name)
        if match is None or folder.is_symlink() or not folder.is_dir():
            continue
        roles = {role: folder / role for role in ROLES if _holds(folder / role, role)}
        roles |= {
            entry.name: entry
            for entry in sorted(folder.iterdir(), key=lambda entry: entry.name)
            if _PER_ARM.fullmatch(entry.name) and _holds(entry, entry.name)
        }
        found.append(Run(folder.name, match["entry"] or "app", folder, MappingProxyType(roles)))
    return tuple(found)


def call_totals(path: Path) -> Mapping[str, object] | None:
    """The `end` line of the call log at `path`; None when it has none, as a run still going has."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - TAIL))
        lines = [line for line in handle.read().splitlines() if line.strip()]
    try:
        last = json.loads(lines[-1]) if lines else None
    except ValueError:
        return None
    return last if isinstance(last, dict) and last.get("kind") == "end" else None


def _holds(path: Path, role: str) -> bool:
    """Whether `path` is the role's kind of entry: a directory for `DIRECTORIES`, else a file."""
    if path.is_symlink():
        return False
    return path.is_dir() if role in DIRECTORIES else path.is_file()


def _natural(path: Path) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(part)) if part.isdecimal() else (1, part) for part in re.split(r"(\d+)", path.name)
    )
