"""`paired --holm-size`: Holm over a family whose absent contrasts sit at p = 1.

ADR `research/paired-contrast-reading` records the reading; `bko.evaluate.holm` holds it.
"""

from __future__ import annotations

import logging
import math

import pytest

from bko.evaluate.holm import holm, sized_holm
from bko.evaluate.paired import holm as paired_holm
from tests.test_evaluate_paired import invocation, paired_lines, run, two_pairs


CLASS_WEIGHT = "smote:class-weight"


def test_holm_size_counts_absent_contrasts_at_one():
    assert holm([0.01, 0.04], size=4) == pytest.approx([0.04, 0.12])


@pytest.mark.parametrize(
    "ps", [[0.01, 0.04], [0.03, 0.01, 0.2], [0.001, 0.02, 0.021, 0.5], [0.3], []]
)
def test_holm_size_equals_padding_with_ones(ps: list[float]):
    assert holm(ps, size=len(ps) + 2) == holm([*ps, 1.0, 1.0])[: len(ps)]


def test_holm_size_below_the_defined_count_is_refused():
    with pytest.raises(ValueError, match="holm size 2 is below the 3 defined p values"):
        holm([0.01, 0.04, 0.03], size=2)


def test_holm_size_counts_no_nan_as_defined():
    found = holm([0.01, math.nan, 0.04], size=2)
    assert found[0] == pytest.approx(0.02)
    assert math.isnan(found[1])
    assert found[2] == pytest.approx(0.04)


def test_the_log_line_counts_no_nan_as_defined(caplog):
    with caplog.at_level(logging.INFO):
        sized_holm([0.01, math.nan, 0.04], size=3)
    assert caplog.messages == ["paired holm-size size=3 defined=2"]


def test_holm_without_size_is_unchanged():
    assert paired_holm is holm
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.6]) == [1.0, 1.0]
    assert holm([]) == []
    assert holm([0.001, 0.02, 0.021, 0.5]) == pytest.approx([0.004, 0.06, 0.06, 0.5])
    assert holm([0.01, 0.04, 0.03], size=3) == holm([0.01, 0.04, 0.03])


def test_paired_holm_size_option(tmp_path, caplog):
    """The second pass of a family of 5 whose other three contrasts never ran."""
    path = two_pairs(tmp_path)
    a_path, a = invocation(tmp_path, "a", path, "smote:none", caplog)
    assert not any("holm-size" in line for line in caplog.messages)
    _, b = invocation(
        *(tmp_path, "b", path, CLASS_WEIGHT, caplog),
        *("--holm-with", str(a_path), "--holm-size", "5"),
    )
    ours, theirs = b["p"][0], a["p"][0]
    assert theirs < ours
    assert b["p_holm"][0] == pytest.approx(min(1.0, max(5 * theirs, 4 * ours)))
    line = "paired holm-size size=5 defined=2"
    assert caplog.messages.count(line) == 1
    [contrast] = paired_lines(caplog)
    assert contrast.endswith(" family=5")
    assert " family=5 undefined=0" in caplog.messages[-1]
    order = [caplog.messages.index(each) for each in (line, contrast, caplog.messages[-1])]
    assert order == sorted(order)


def test_paired_refuses_a_size_below_the_family_with_its_joined_files(tmp_path, caplog):
    """One contrast of its own fits a family of 1; the joined file's makes it 2."""
    path = two_pairs(tmp_path)
    a_path, _ = invocation(tmp_path, "a", path, "smote:none", caplog)
    argv = ["paired", str(path), "--pair", CLASS_WEIGHT, "--measure", "recall", "--scope", "all"]
    assert run([*argv, "--holm-size", "1"], caplog=caplog)[0] == 0
    assert run([*argv, "--holm-with", str(a_path), "--holm-size", "1"], caplog=caplog) == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == ["holm size 1 is below the 2 defined p values of the family"]


@pytest.mark.parametrize("size", ["0", "-1", "2.5", "many"])
def test_a_size_that_is_no_positive_whole_number_is_a_usage_error(tmp_path, size):
    path = two_pairs(tmp_path)
    argv = ["paired", str(path), "--pair", "smote:none", "--measure", "recall", "--scope", "all"]
    with pytest.raises(SystemExit) as stopped:
        run([*argv, f"--holm-size={size}"])
    assert stopped.value.code == 2
