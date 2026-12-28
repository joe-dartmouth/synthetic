"""Every `RUNS` entry and arm spec of `origin/main` before the draw units keeps its value.

A recorded run folder is re-read under its `RUNS` entry and its arms' specs, so a unit that adds
runs or arms may change neither (`tasks/direct-index.md`, What every unit relies on). `ADDED` holds
the run keys each later unit adds, in landing order, and `ADDED_DIGESTS` one digest per unit; a unit
that adds runs appends its keys and their digest, and edits no earlier value.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from itertools import combinations
from typing import Final

from bko.evaluate.direct import WRAPPERS
from bko.evaluate.direct_arms import COHERENT_ARMS, DIRECT_ARMS
from bko.evaluate.named_runs import RUNS


ADDED: Final[tuple[frozenset[str], ...]] = ()
"""The `RUNS` keys each unit after the base commit adds, in landing order."""

ADDED_DIGESTS: Final[tuple[str, ...]] = ()
"""`_runs_digest` of each `ADDED` layer, taken when its unit lands."""

LATER: Final[frozenset[str]] = frozenset[str]().union(*ADDED)
"""Every key of `RUNS` the base commit lacks."""

BASE_DIGEST: Final = "2983c1f7a40406a28c0a3f29b9c710de20a5ef59cef82759d09aa1cd70d3743f"
"""`_runs_digest` of every key of `RUNS` at the base commit, `90bb1d599`."""

BASE_ARMS: Final = (
    *("bko-direct", "bko-logic", "bko-direct-pram", "bko-nomap", "bko-capped", "bko-micro"),
    *("bko-tree", "bko-hier-0", "bko-hier-w", "bko-hier-closed", "bko-coherent", "bko-direct-2"),
    *("bko-donor", "bko-pool-random", "bko-pool-all", "bko-kb"),
)
"""Every key of `DIRECT_ARMS` at the base commit, in its order."""

ARMS_DIGEST: Final = "a2f2dcad252150bca9e07e2522bbdbac5d85a0098d22f7970bc7cab3929b7d83"
"""The sha256 of each `BASE_ARMS` arm's name, spec params and wrapping at the base commit. `params`
holds only the fields off their defaults, so a new field at its default moves nothing here."""


def _runs_digest(keys: Iterable[str]) -> str:
    """The sha256 of `<key>\\t<repr(NamedRun)>\\n` over `keys`, read from `RUNS`."""
    lines = "".join(f"{key}\t{RUNS[key]!r}\n" for key in keys)
    return hashlib.sha256(lines.encode()).hexdigest()


def test_base_runs_unchanged() -> None:
    assert RUNS.keys() >= LATER
    assert _runs_digest(key for key in RUNS if key not in LATER) == BASE_DIGEST


def test_each_layer_of_added_runs_is_unchanged() -> None:
    assert all(first.isdisjoint(second) for first, second in combinations(ADDED, 2))
    assert tuple(_runs_digest(k for k in RUNS if k in layer) for layer in ADDED) == ADDED_DIGESTS


def test_base_arm_specs_unchanged() -> None:
    lines = "".join(
        f"{(name, DIRECT_ARMS[name].params(), name in COHERENT_ARMS, name in WRAPPERS)!r}\n"
        for name in BASE_ARMS
    )
    assert hashlib.sha256(lines.encode()).hexdigest() == ARMS_DIGEST
