"""The parts of each comparator's `fit.py` the gate can run without the tool.

Each script imports its tool inside `main`, so loading it by path imports the standard library
alone: ForestDiffusion's encoding and its decoding fix run here on pandas and NumPy from the lock,
with a stand-in for the package's class, and the shared upstream check runs on a real git repository
(ADR `tooling/out-of-lock-comparator-arms`; the real fits run under `make <tool>-test`).
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from tests._corpus import REPO_ROOT


def script(tool: str) -> ModuleType:
    """`bench/<tool>/fit.py`, loaded by path as its own module."""
    path = REPO_ROOT / "bench" / tool / "fit.py"
    spec = importlib.util.spec_from_file_location(f"fit_{tool.replace('-', '_')}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCHEMA = {
    "label": "y",
    "columns": [
        {"name": "age", "kind": "whole", "range": [0, 120]},
        {"name": "sex", "kind": "categorical", "codes": [0, 1]},
        {"name": "cp", "kind": "categorical", "codes": [1, 2, 3, 4]},
        {"name": "one", "kind": "categorical", "codes": [5]},
        {"name": "chol", "kind": "fractional", "range": [0.0, 600.0]},
        {"name": "y", "kind": "label", "codes": [0, 1]},
    ],
}


def test_forest_diffusions_encoding_codes_each_categorical_column_by_position():
    fit = script("forest-diffusion")
    train = pd.DataFrame(
        {
            "age": [50, 61, 47],
            "sex": [1, 0, 1],
            "cp": [4, 2, 3],
            "one": [5, 5, 5],
            "chol": [200.5, 180.0, 240.25],
            "y": [1, 0, 1],
        }
    )
    levels, indexes, x = fit._encoding(SCHEMA, train, np)
    assert {name: list(codes) for name, codes in levels.items()} == {
        "sex": [0, 1],
        "cp": [2, 3, 4],
        "one": [5],
    }
    assert indexes == {"bin_indexes": [1], "cat_indexes": [2], "int_indexes": [0, 3]}
    assert list(x.columns) == ["age", "sex", "cp", "one", "chol"]
    assert x["cp"].tolist() == [2.0, 0.0, 1.0]
    assert x["one"].tolist() == [0.0, 0.0, 0.0]
    assert (x.dtypes == "float64").all()


class Package:
    """Stands in for `ForestDiffusionModel`: the attributes its `clean_onehot_data` reads."""

    def __init__(self, before: list[str], after: list[str]) -> None:
        self.cat_indexes = [0]
        self.X_names_before = pd.Index(before)
        self.X_names_after = pd.Index(after)


def test_the_decoding_fix_keeps_column_12s_dummies_out_of_column_2s_group():
    """The package groups by the substring `2_`, which `12_1` holds too; `_exact` by the prefix."""
    exact = script("forest-diffusion")._exact(Package, np, pd)
    model = exact(["2", "12"], ["2_1", "2_2", "12_1", "12_2"])
    values = np.array([[0.9, 0.1, 0.2, 0.8], [0.1, 0.2, 0.3, 0.4]])
    decoded = model.clean_onehot_data(values.copy())
    assert decoded.tolist() == [[1.0, 2.0], [0.0, 0.0]]
    assert decoded.flags.writeable


def test_the_decoding_fix_leaves_a_frame_without_categorical_columns_alone():
    exact = script("forest-diffusion")._exact(Package, np, pd)
    model = exact(["a"], ["a"])
    model.cat_indexes = []
    values = np.array([[0.3]])
    assert model.clean_onehot_data(values) is values


def git(cwd: Path, *argv: str) -> str:
    """`git <argv>` in `cwd`, its stdout stripped."""
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        ["git", *argv],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def common() -> ModuleType:
    """`bench/common/fit_script.py`, loaded by path as its own module."""
    path = REPO_ROOT / "bench" / "common" / "fit_script.py"
    spec = importlib.util.spec_from_file_location("bench_fit_script", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def locked(tmp_path: Path) -> tuple[ModuleType, Path, str]:
    """`fit_script` with a tool directory in `tmp_path`: a one-commit `upstream/`, locked at it."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "--quiet")
    (upstream / "arf.py").write_text("x = 1\n", encoding="utf-8")
    git(upstream, "add", "arf.py")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false")
    git(upstream, *identity, "commit", "-qm", "c")
    commit = git(upstream, "rev-parse", "HEAD")
    (tmp_path / "upstream.lock").write_text(f"https://example.org/a/b {commit}\n")
    return common(), upstream, commit


@pytest.mark.parametrize("tool", ["arf", "tabsyn", "cuts"])
def test_each_cloned_tool_checks_its_upstream_through_the_shared_check(tool):
    source = (REPO_ROOT / "bench" / tool / "fit.py").read_text(encoding="utf-8")
    assert f'fit_script.upstream_commit(HERE, "{tool}")' in source
    assert "def _commit" not in source


def test_the_upstream_check_passes_a_clean_tree_at_the_commit(locked, tmp_path):
    fit_script, upstream, commit = locked
    (upstream / "__pycache__").mkdir()
    (upstream / "__pycache__" / "arf.cpython-312.pyc").write_bytes(b"bytecode")
    assert fit_script.upstream_commit(tmp_path, "arf") == f"https://example.org/a/b@{commit}"


@pytest.mark.parametrize(
    "change",
    [
        lambda up: (up / "arf.py").write_text("x = 2\n"),
        lambda up: (up / "planted.py").write_text("x = 3\n"),
    ],
    ids=["modified", "untracked"],
)
def test_the_upstream_check_refuses_a_tree_its_commit_does_not_hold(locked, tmp_path, change):
    fit_script, upstream, _ = locked
    change(upstream)
    with pytest.raises(SystemExit, match=r"holds files its commit does not(.|\n)*make cuts-env"):
        fit_script.upstream_commit(tmp_path, "cuts")


def test_the_upstream_check_refuses_another_commit(locked, tmp_path):
    fit_script, _, _ = locked
    (tmp_path / "upstream.lock").write_text(f"https://example.org/a/b {'0' * 40}\n")
    with pytest.raises(SystemExit, match=r"not 0000.*make tabsyn-env"):
        fit_script.upstream_commit(tmp_path, "tabsyn")
