"""The parts of each comparator's `fit.py` the gate can run without the tool.

Each script imports its tool inside `main`, so loading it by path imports the standard library
alone: ForestDiffusion's encoding and its decoding fix run here on pandas and NumPy from the lock,
with a stand-in for the package's class, GReaT's Trainer arguments are read through a stand-in
`be_great`, the shared upstream check runs on a real git repository, and
`bench/common/fit_script.py`'s provenance, driver, determinism and probe run on a stand-in torch
(ADR `tooling/out-of-lock-comparator-arms`; the real fits run under `make <tool>-test`).
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bko.baselines.bench_given import schema
from bko.baselines.bench_spec import BENCH
from bko.baselines.request import Method
from bko.datasets.uci import UCI_FRAME
from bko.ontology.frames import DIABETES_FRAME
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


class FakeTorch:
    """Stands in for torch: what `write_provenance`, `deterministic` and `cuda_seen` read."""

    def __init__(self, *, available: bool = True) -> None:
        self.__version__ = "2.14.1+cu130"
        self.version = SimpleNamespace(cuda="13.0")
        self.cuda = SimpleNamespace(
            get_device_name=lambda index: f"GPU {index}", is_available=lambda: available
        )
        self.backends = SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(benchmark=True, allow_tf32=False),
        )
        self.seeds: list[int] = []
        self.deterministic: list[bool] = []

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def use_deterministic_algorithms(self, on: bool) -> None:
        self.deterministic.append(on)


def nvidia_smi(code: int, out: str) -> Callable[..., subprocess.CompletedProcess[str]]:
    """A `subprocess.run` whose `nvidia-smi` exits `code` with `out` on stdout."""

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, code, out, "no device\n")

    return run


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_parser_takes_each_device(device):
    assert common().parser(None).parse_args(["--device", device]).device == device


def test_a_cuda_fits_provenance_names_its_gpu_driver_cuda_and_torch(tmp_path, monkeypatch):
    fit_script = common()
    monkeypatch.setattr(fit_script.subprocess, "run", nvidia_smi(0, "580.1\n"))
    path = tmp_path / "provenance.json"
    fit_script.write_provenance(
        path, device="cuda", implementation="t", packages=("numpy",), torch=FakeTorch()
    )
    found = json.loads(path.read_text(encoding="utf-8"))
    assert (found["gpu"], found["driver"], found["cuda"], found["torch"]) == (
        "GPU 0",
        "580.1",
        "13.0",
        "2.14.1+cu130",
    )


def test_a_cpu_fit_on_torch_records_torch_alone(tmp_path):
    path = tmp_path / "provenance.json"
    common().write_provenance(
        path, device="cpu", implementation="t", packages=(), torch=FakeTorch()
    )
    found = json.loads(path.read_text(encoding="utf-8"))
    assert (found["gpu"], found["driver"], found["cuda"]) == (None, None, None)
    assert found["torch"] == "2.14.1+cu130"


def _raises(error: BaseException) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(*_: object, **__: object) -> subprocess.CompletedProcess[str]:
        raise error

    return run


@pytest.mark.parametrize(
    ("run", "reason"),
    [
        (_raises(OSError("no nvidia-smi")), "did not run: no nvidia-smi"),
        (_raises(subprocess.TimeoutExpired(["nvidia-smi"], 60)), "did not run"),
        (nvidia_smi(9, ""), "exited 9"),
        (nvidia_smi(0, "  \n"), "exited 0 with ''"),
    ],
    ids=["missing", "timeout", "exit", "empty"],
)
def test_an_unread_driver_is_none_with_a_stderr_line(monkeypatch, capsys, run, reason):
    fit_script = common()
    monkeypatch.setattr(fit_script.subprocess, "run", run)
    assert fit_script.driver() is None
    err = capsys.readouterr().err
    assert err.startswith("driver: nvidia-smi ")
    assert reason in err


def test_deterministic_seeds_torch_numpy_and_random_and_fixes_the_algorithms_with_tf32():
    fit_script = common()
    torch = FakeTorch()
    fit_script.deterministic(torch, np, 7)
    first = (np.random.random(), random.random())  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    fit_script.deterministic(torch, np, 7)
    again = (np.random.random(), random.random())  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    assert again == first
    assert torch.seeds == [7, 7]
    assert torch.deterministic == [True, True]
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True


def test_a_probe_without_cuda_says_what_torch_it_ran(capsys):
    fit_script = common()
    assert fit_script.cuda_seen(FakeTorch(), "tabsyn")
    assert capsys.readouterr().err == ""
    assert not fit_script.cuda_seen(FakeTorch(available=False), "tabsyn")
    assert capsys.readouterr().err == (
        "tabsyn: torch 2.14.1+cu130, built for CUDA 13.0, torch.cuda.is_available() is False\n"
    )


@pytest.mark.parametrize(
    ("frame", "refused"), [(DIABETES_FRAME, False), (UCI_FRAME, True)], ids=["diabetes", "uci"]
)
def test_cuts_refuses_its_spec_on_a_frame_other_than_its_constraints(frame, refused):
    check = script("cuts")._check
    parameters = dict(BENCH[Method.CUTS].parameters)
    if refused:
        with pytest.raises(SystemExit, match="the constraints are diabetes's, not uci's"):
            check(parameters, schema(frame))
    else:
        check(parameters, schema(frame))


class FakeGReaT:
    """Stands in for `be_great.great.GReaT`: keeps the base model's path and keyword arguments."""

    def __init__(self, llm: str, **kwargs: object) -> None:
        self.llm, self.kwargs = llm, kwargs


def test_greats_trainer_takes_bf16_compile_the_seed_and_no_checkpoint(tmp_path, monkeypatch):
    fit = script("great")
    great = SimpleNamespace(GReaT=FakeGReaT, AutoTokenizer=object(), AutoModelForCausalLM=object())
    monkeypatch.setitem(sys.modules, "be_great.great", great)
    weights = []
    for name in fit.FILES:
        (tmp_path / name).write_text("", encoding="utf-8")
        weights.append(str(tmp_path / name))
    parameters = {"epochs": 85, "batch_size": 32, "learning_rate": 5e-5}
    model = fit.untrained(weights, tmp_path / "work", parameters, 3)
    assert model.llm == str(tmp_path / "work" / "gpt2-medium")
    assert model.kwargs == {
        "experiment_dir": str(tmp_path / "work" / "great"),
        "epochs": 85,
        "batch_size": 32,
        "learning_rate": 5e-5,
        "seed": 3,
        "data_seed": 3,
        "save_strategy": "no",
        "bf16": True,
        "torch_compile": True,
    }
