"""The tree-ensemble comparators' runs: each tool beside `bko-direct` on E12's and E13's frames."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from bko.baselines.request import Method
from bko.evaluate.experiment import DIRECT_ARM, REAL_ARM
from bko.evaluate.named_runs import RUNS, wholes_of
from bko.evaluate.reference import REFERENCE
from bko.evaluate.runs_comparators import COMPARATOR_RUNS, comparator_runs


TIERS = [(str(Method.ARF), 100, "abcdefghij"), (str(Method.FOREST_DIFFUSION), 10, "abcde")]
"""Each tool with its holdout count and slice letters, from its pilot on E6 thin holdout 0 (ADR
`research/tree-ensemble-comparators`, Pilot measurements)."""

BASES = [("thin", "e12-thin"), ("empty", "e12-empty"), ("synthea", "e13-controls")]
"""Each comparator family with the run whose frame, removal, settings and dataset it keeps."""

MAIN_DIGEST = "8c184ff67c540022c4db022a1f3c864b9c6b62bdf1fb89ecfbf32e937115c369"
"""The sha256 of `<key>\\t<repr(NamedRun)>\\n` over every key of `RUNS` at `origin/main` before
the comparators' runs, in `RUNS`' order."""


@pytest.mark.parametrize(("tool", "holdouts", "letters"), TIERS)
@pytest.mark.parametrize(("family", "base"), BASES)
def test_every_comparator_run_scores_none_real_bko_direct_and_one_tool_at_one_attempt(
    tool, holdouts, letters, family, base
):
    name = f"b6-{tool}-{family}"
    run, whole = RUNS[name], RUNS[base]
    assert run.experiment == dataclasses.replace(
        whole.experiment,
        arms=("none", REAL_ARM, DIRECT_ARM, tool),
        candidate=DIRECT_ARM,
        comparators=(tool, "none"),
        replica_arms=(),
        attempts=1,
        holdout_seeds=tuple(range(holdouts)),
    )
    assert (run.settings, run.dataset) == (whole.settings, whole.dataset)
    assert REFERENCE[name] == DIRECT_ARM
    slices = [key for key in COMPARATOR_RUNS if key.startswith(name) and key != name]
    assert slices == [f"{name}{letter}" for letter in letters]
    seeds = [seed for key in slices for seed in RUNS[key].experiment.holdout_seeds]
    assert seeds == list(range(holdouts))
    for key in slices:
        assert wholes_of(key) == {name}


def test_comparator_runs_cut_each_frame_into_its_slices():
    runs = comparator_runs("b6", "arf", holdouts=10, slices=5, frames=("synthea",))
    assert list(runs) == ["b6-arf-synthea", *(f"b6-arf-synthea{letter}" for letter in "abcde")]
    assert runs["b6-arf-synthea"].experiment.holdout_seeds == tuple(range(10))
    assert runs["b6-arf-syntheaa"].experiment.holdout_seeds == (0, 1)


def test_comparator_runs_refuse_an_unknown_frame():
    with pytest.raises(KeyError):
        comparator_runs("b6", "arf", holdouts=10, slices=5, frames=("crc",))


def test_run_names_precede_p1_id():
    keys = list(RUNS)
    block = list(COMPARATOR_RUNS)
    start = keys.index("p1-id") - len(block)
    assert keys[start : keys.index("p1-id")] == block
    assert all(key.startswith("b6-") for key in block)


def test_no_existing_run_changed():
    lines = "".join(f"{key}\t{run!r}\n" for key, run in RUNS.items() if key not in COMPARATOR_RUNS)
    assert hashlib.sha256(lines.encode()).hexdigest() == MAIN_DIGEST
