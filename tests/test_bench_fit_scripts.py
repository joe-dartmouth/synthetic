"""The parts of each comparator's `fit.py` the gate can run without the tool.

Each script imports its tool inside `main`, so loading it by path imports the standard library
alone: ForestDiffusion's encoding and its decoding fix run here on pandas and NumPy from the lock,
with a stand-in for the package's class; ARF's `truncnorm`, drawing a leaf SciPy refuses as its
mean, and its install into a stand-in for `arfpy.arf` run on the lock's NumPy and SciPy; CuTS's
draw with no accepted row runs through a stand-in synthesizer; GReaT's
Trainer arguments, load flags, model directory, prompts and batched generation, and
REaLTabFormer's column order, seed encoding and empty-sample
fallback, run through stand-ins for their packages; the shared upstream check runs on a real git
repository; and `bench/common/fit_script.py`'s provenance, driver, determinism and probe run on a
stand-in torch, its draw helpers on the lock's pandas (ADR `tooling/out-of-lock-comparator-arms`;
the real fits run under `make <tool>-test`).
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
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from bko.baselines.bench_given import given_fields, given_of, schema
from bko.baselines.bench_spec import BENCH
from bko.baselines.request import Method
from bko.datasets.uci import UCI_FRAME
from bko.ontology.frames import DIABETES_FRAME
from tests._baselines_fixtures import common_split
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


def leaves(loc: list[float], scale: list[float]) -> dict[str, pd.Series]:
    """arfpy's `forge` arguments for one column over leaves of these means and spreads in 0-10."""
    index = range(3, 3 + len(loc))
    mean, spread = pd.Series(loc, index=index), pd.Series(scale, index=index)
    return {"a": (0.0 - mean) / spread, "b": (10.0 - mean) / spread, "loc": mean, "scale": spread}


def drawn_at(seed: int, distribution: Any, size: int) -> np.ndarray:
    """`distribution.rvs(size=size)` after seeding NumPy's global generator, as `fit.py` does."""
    np.random.seed(seed)
    return distribution.rvs(size=size)


def point_mass() -> Callable[..., Any]:
    """ARF's `truncnorm`, its lines written through `bench/common/fit_script.py`'s `progress`."""
    return script("arf")._point_mass(np, scipy.stats, common().progress)


def test_arfs_truncnorm_passes_a_call_scipy_accepts_through_byte_for_byte(capsys):
    """Spread leaves and a zero-spread leaf inside its bounds: arfpy's own call and bytes."""
    truncnorm = point_mass()
    arguments = leaves([2.0, 5.0, 7.5, 9.0], [1.0, 0.0, 2.0, 0.25])
    expected = drawn_at(87, scipy.stats.truncnorm(**arguments), 4)
    assert expected[[1]].tolist() == [5.0]
    assert drawn_at(87, truncnorm(**arguments), 4).tobytes() == expected.tobytes()
    assert capsys.readouterr().err == ""


def test_arfs_truncnorm_draws_a_leaf_scipy_refuses_as_its_value_and_keeps_the_others(capsys):
    """A one-record leaf's NaN spread and a zero spread on its bound: SciPy refuses the call."""
    truncnorm = point_mass()
    arguments = leaves([0.0, 5.0, 7.5, 9.0], [0.0, 1.0, float("nan"), 0.25])
    with pytest.raises(ValueError, match="Domain error"):
        scipy.stats.truncnorm(**arguments).rvs(size=4)
    accepted = leaves([2.0, 5.0, 7.5, 9.0], [1.0, 1.0, 1.0, 0.25])
    others = drawn_at(87, scipy.stats.truncnorm(**accepted), 4)[[1, 3]]
    drawn = drawn_at(87, truncnorm(**arguments), 4)
    assert drawn[[0, 2]].tolist() == [0.0, 7.5]
    assert drawn[[1, 3]].tobytes() == others.tobytes()
    assert capsys.readouterr().err == (
        "arf: point-mass leaves=2 of 4 nan_scale=1 nan_bound=1 other=0\n"
    )


def test_arfs_truncnorm_draws_nothing_when_scipy_refuses_every_leaf():
    truncnorm = point_mass()
    np.random.seed(87)
    state = np.random.get_state()[1].copy()
    drawn = truncnorm(**leaves([0.0, 5.0], [0.0, float("nan")])).rvs(size=2)
    assert drawn.tolist() == [0.0, 5.0]
    assert (np.random.get_state()[1] == state).all()


@pytest.mark.parametrize("scale", [[1.0, 2.0], [0.0, 1.0]], ids=["accepted", "refused"])
def test_arfs_truncnorm_refuses_a_size_other_than_its_leaves(scale):
    truncnorm = point_mass()
    with pytest.raises(ValueError, match=r"^truncnorm asked for 3 draws over \(2,\) leaves$"):
        truncnorm(**leaves([2.0, 5.0], scale)).rvs(size=3)


@pytest.mark.parametrize(
    ("arguments", "value"),
    [
        (leaves([10.0, 5.0], [0.0, 1.0]), 10.0),
        ({"a": [-1.0, -1.0], "b": [1.0, 1.0], "loc": [5.0, 5.0], "scale": [-1.0, 1.0]}, 5.0),
        ({"a": [1.0, -1.0], "b": [1.0, 1.0], "loc": [5.0, 5.0], "scale": [1.0, 1.0]}, 5.0),
    ],
    ids=["nan-upper-bound", "negative-scale", "equal-finite-bounds"],
)
def test_arfs_truncnorm_draws_each_other_leaf_scipy_refuses_as_its_value(arguments, value):
    """A zero spread on its upper bound, and two leaves arfpy's spreads never give."""
    with pytest.raises(ValueError, match="Domain error"):
        scipy.stats.truncnorm(**arguments).rvs(size=2)
    drawn = drawn_at(87, point_mass()(**arguments), 2)
    assert drawn[0] == value
    assert 0.0 <= drawn[1] <= 10.0


ARFPY = """import pandas as pd
import scipy


class arf:
    def __init__(self, x, **parameters):
        self.x = x

    def forde(self):
        return None

    def forge(self, n):
        loc = pd.Series([4.0] * n)
        scale = pd.Series([0.0] * n)
        a, b = (4.0 - loc) / scale, (4.0 - loc) / scale
        x = scipy.stats.truncnorm(a=a, b=b, loc=loc, scale=scale).rvs(size=n)
        return pd.DataFrame({"x": x, "y": self.x["y"].iloc[:n].reset_index(drop=True)})
"""
"""A stand-in for `arfpy.arf`: `forge` reaches SciPy as arfpy does, every leaf of zero spread."""


def stand_in_arfpy(tmp_path: Path, source: str = ARFPY) -> ModuleType:
    """`source` written to `tmp_path` and loaded as its own module, where `inspect` reads it."""
    path = tmp_path / "stand_in_arf.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("stand_in_arf", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arfs_install_gives_forge_the_point_mass_and_leaves_scipy_alone(tmp_path, capsys):
    arf_module = stand_in_arfpy(tmp_path)
    scipys = scipy.stats.truncnorm
    with pytest.raises(ValueError, match="Domain error"):
        arf_module.arf(pd.DataFrame({"y": [0, 1]})).forge(2)
    script("arf").install(arf_module, np, scipy.stats, common().progress)
    drawn = arf_module.arf(pd.DataFrame({"y": [0, 1]})).forge(2)
    assert drawn["x"].tolist() == [4.0, 4.0]
    assert "arf: point-mass leaves=2 of 2 " in capsys.readouterr().err
    assert scipy.stats.truncnorm is scipys


@pytest.mark.parametrize(
    "change",
    [
        lambda source: source + "\nCHI = scipy.stats.chi2\n",
        lambda source: source.replace("scipy.stats.truncnorm(", "scipy.stats.norm("),
        lambda source: source.replace("import scipy\n", "import scipy\nscipy = None\n"),
    ],
    ids=["another-scipy-use", "no-truncnorm-call", "scipy-not-scipy"],
)
def test_arfs_install_refuses_an_arfpy_reaching_scipy_otherwise(tmp_path, change):
    arf_module = stand_in_arfpy(tmp_path, change(ARFPY))
    with pytest.raises(RuntimeError, match="no longer reaches SciPy"):
        script("arf").install(arf_module, np, scipy.stats, common().progress)


def test_arfs_main_installs_the_point_mass_before_it_fits(tmp_path, monkeypatch, capsys):
    """`main` on a stand-in `arfpy.arf` whose every leaf SciPy refuses draws each as its value."""
    fit_script = common()
    monkeypatch.setattr(fit_script, "upstream_commit", lambda here, tool: "arfpy-url@c0ffee")

    def serve(fit: Callable[[], None], draw: Callable[[int, Path], None]) -> int:
        fit()
        draw(3, tmp_path / "drawn.csv")
        return 0

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "fit_script", fit_script)
    monkeypatch.setitem(sys.modules, "session", SimpleNamespace(serve=serve))
    monkeypatch.setitem(sys.modules, "arfpy.arf", stand_in_arfpy(tmp_path))
    pd.DataFrame({"x": [4.0, 4.0, 4.0], "y": [0, 1, 0]}).to_csv(tmp_path / "train.csv", index=False)
    columns = [{"name": "x", "kind": "fractional"}, {"name": "y", "kind": "label", "codes": [0, 1]}]
    (tmp_path / "schema.json").write_text(json.dumps({"label": "y", "columns": columns}))
    (tmp_path / "parameters.json").write_text(json.dumps({"parameters": {}}))
    argv = ["--train", str(tmp_path / "train.csv"), "--schema", str(tmp_path / "schema.json")]
    argv += ["--seed", "87", "--device", "cpu", "--parameters", str(tmp_path / "parameters.json")]
    argv += ["--work", str(tmp_path), "--provenance", str(tmp_path / "provenance.json")]
    assert script("arf").main(argv) == 0
    drawn = pd.read_csv(tmp_path / "drawn.csv")
    assert drawn["x"].tolist() == [4.0, 4.0, 4.0]
    assert drawn["y"].tolist() == [0, 1, 0]
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    assert provenance["implementation"] == (
        "arfpy arfpy-url@c0ffee, forge's truncnorm drawn by fit.py's _point_mass"
    )
    assert "arf: point-mass leaves=3 of 3 nan_scale=0 nan_bound=3 other=0\n" in (
        capsys.readouterr().err
    )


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


def test_a_fits_settings_hold_its_tf32_flags_then_the_tools_own(tmp_path):
    path = tmp_path / "provenance.json"
    torch = FakeTorch()
    torch.backends.cuda.matmul.allow_tf32 = True
    common().write_provenance(
        path, device="cpu", implementation="t", packages=(), torch=torch, settings={"bf16": True}
    )
    found = json.loads(path.read_text(encoding="utf-8"))
    assert found["settings"] == {"tf32_matmul": True, "tf32_cudnn": False, "bf16": True}
    common().write_provenance(path, device="cpu", implementation="t", packages=())
    assert json.loads(path.read_text(encoding="utf-8"))["settings"] == {}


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


@pytest.mark.parametrize(("asked", "sampled"), [(2, 2), (1, 2)])
def test_a_cuts_draw_with_no_accepted_row_writes_the_header_and_a_line(
    tmp_path, monkeypatch, capsys, asked, sampled
):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "bench" / "common"))
    calls: list[tuple[int, str, int]] = []

    def generate(rows: int, program: str, *, max_trials: int) -> np.ndarray:
        calls.append((rows, program, max_trials))
        return np.empty((0, 12))

    def decode(*_: object, **__: object) -> None:
        pytest.fail("upstream's decoder raises on a batch of no row")

    synthesizer = SimpleNamespace(
        dataset=SimpleNamespace(decode_full_one_hot_batch=decode, features={}),
        generate_data_with_rejection_sampling=generate,
    )
    out = tmp_path / "draw.csv"
    script("cuts")._drawn(synthesizer, asked, "PROGRAM", out, SCHEMA)
    assert out.read_text(encoding="utf-8") == "age,sex,cp,one,chol,y\n"
    assert calls == [(sampled, "PROGRAM", 1000)]
    assert f"rejection sampling asked {asked} rows, got 0\n" in capsys.readouterr().err


def test_a_cuts_draw_short_of_its_rows_writes_the_ones_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "bench" / "common"))
    row = {"age": "61", "sex": "1", "cp": "4", "one": "5", "chol": "233.5", "y": "0"}
    synthesizer = SimpleNamespace(
        dataset=SimpleNamespace(
            features=dict.fromkeys(row),
            decode_full_one_hot_batch=lambda batch, **_: [list(row.values())] * len(batch),
        ),
        generate_data_with_rejection_sampling=lambda *_, **__: np.zeros((2, 12)),
    )
    out = tmp_path / "draw.csv"
    script("cuts")._drawn(synthesizer, 3, "PROGRAM", out, SCHEMA)
    assert out.read_text(encoding="utf-8") == "age,sex,cp,one,chol,y\n" + "61.0,1,4,5,233.5,0\n" * 2
    assert "rejection sampling asked 3 rows, got 2\n" in capsys.readouterr().err


class FakeGReaT:
    """Stands in for `be_great.great.GReaT`: keeps the base model's path and keyword arguments."""

    def __init__(self, llm: str, **kwargs: object) -> None:
        self.llm, self.kwargs = llm, kwargs


class Auto:
    """Stands in for a transformers `Auto*` class: records each `from_pretrained` call."""

    def __init__(self) -> None:
        self.loads: list[tuple[str, dict[str, object]]] = []

    def from_pretrained(self, name: str, **kwargs: object) -> str:
        self.loads.append((name, kwargs))
        return name


def gpt2_files(directory: Path) -> list[str]:
    """An empty file under each of GReaT's `FILES` names in `directory`, as `--weights` paths."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in script("great").FILES:
        (directory / name).write_text("", encoding="utf-8")
    return [str(directory / name) for name in script("great").FILES]


def test_greats_trainer_takes_bf16_compile_the_seed_and_no_checkpoint(tmp_path, monkeypatch):
    fit = script("great")
    great = SimpleNamespace(GReaT=FakeGReaT, AutoTokenizer=Auto(), AutoModelForCausalLM=Auto())
    monkeypatch.setitem(sys.modules, "be_great.great", great)
    parameters = {"epochs": 85, "batch_size": 32, "learning_rate": 5e-5}
    model = fit._untrained(gpt2_files(tmp_path / "files"), tmp_path / "work", parameters, 3)
    assert Path(model.llm).name == "gpt2-medium"
    assert sorted(path.name for path in Path(model.llm).iterdir()) == sorted(fit.FILES)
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


def test_greats_loads_read_local_files_and_the_model_safetensors_without_hub_kernels():
    fit = script("great")
    tokenizer, model = Auto(), Auto()
    great = SimpleNamespace(AutoTokenizer=tokenizer, AutoModelForCausalLM=model)
    fit._offline(great)
    great.AutoTokenizer.from_pretrained("here")
    great.AutoModelForCausalLM.from_pretrained("here", dtype="x")
    assert tokenizer.loads == [("here", {"local_files_only": True})]
    assert model.loads == [
        (
            "here",
            {"local_files_only": True, "use_safetensors": True, "use_kernels": False, "dtype": "x"},
        )
    ]


@pytest.mark.parametrize(
    "weights",
    [
        lambda files: [*files[:-1]],
        lambda files: [*files[:-1], files[0]],
        lambda files: [*files, files[0]],
    ],
    ids=["missing", "a-file-twice-in-place-of-one", "duplicate"],
)
def test_greats_model_directory_refuses_any_set_but_its_files(tmp_path, weights):
    fit = script("great")
    with pytest.raises(SystemExit, match="great needs GPT-2 medium's files"):
        fit._model_directory(weights(gpt2_files(tmp_path / "files")), tmp_path / "model")


def test_greats_model_directory_refuses_a_reused_work_directory(tmp_path):
    fit = script("great")
    files = gpt2_files(tmp_path / "files")
    fit._model_directory(files, tmp_path / "model")
    with pytest.raises(SystemExit, match="exists; each fit needs a work directory of its own"):
        fit._model_directory(files, tmp_path / "model")


def test_greats_text_and_generation_length_follow_its_training_text():
    fit = script("great")
    assert fit._text({"age": 54, "sex": " 1 "}) == "age is 54, sex is 1"

    def tokenizer(text: str) -> dict[str, list[int]]:
        return {"input_ids": list(range(len(text.split())))}

    train = pd.DataFrame({"age": [54, 7], "sex": [1, 0]})
    words = ["age", "is", "54,", "sex", "is", "1"]
    assert fit._max_length(tokenizer, train) == len(words) + 2


def test_greats_compiled_graph_count_is_dynamos_unique_graphs():
    counters = {"stats": {"unique_graphs": 4}}
    assert script("great")._compiled_graphs(SimpleNamespace(counters=counters)) == 4


class Ids:
    """Stands in for a token tensor: its rows, each a list of token ids."""

    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    def to(self, device: object) -> Ids:
        return self

    def unsqueeze(self, dim: int) -> Ids:
        return Ids([self.rows[0]])

    def repeat(self, times: int, _: int) -> Ids:
        return Ids(self.rows * times)

    def __ne__(self, other: object) -> Ids:  # ty: ignore[invalid-method-override]
        return self

    def long(self) -> Ids:
        return self


class Tokenizer:
    """Stands in for GPT-2's tokenizer: one id per character, padding at 0."""

    pad_token_id = 0

    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


class Generating:
    """Stands in for GReaT after its fit: a tokenizer, a model recording each `generate` batch."""

    def __init__(self) -> None:
        self.columns = ["text"]
        self.device = "cpu"
        self.tokenizer = Tokenizer()
        self.batches: list[tuple[str, int]] = []
        self.model = SimpleNamespace(generate=self.generate)

    def _resolve_device(self, device: str) -> None:
        self.device = device

    def generate(self, *, input_ids: Ids, **kwargs: object) -> list[list[int]]:
        assert kwargs["do_sample"] is True
        assert (kwargs["max_length"], kwargs["temperature"]) == (40, 0.7)
        prompt = "".join(chr(c) for c in input_ids.rows[0])
        self.batches.append((prompt, len(input_ids.rows)))
        return input_ids.rows


def test_greats_draw_generates_each_distinct_prompts_rows_in_batches(monkeypatch):
    fit = script("great")
    torch = SimpleNamespace(tensor=lambda ids: Ids([list(ids)]))
    utils = SimpleNamespace(
        _convert_tokens_to_text=lambda tokens, _: ["".join(chr(c) for c in t) for t in tokens],
        _convert_text_to_tabular_data=lambda texts, columns: pd.DataFrame({columns[0]: texts}),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "be_great.great_utils", utils)
    model = Generating()
    prompts = ["a is 1,"] * (fit.BATCH * 2 + 5) + ["a is 2,"] * 3
    found = fit._generated(model, prompts, {"max_length": 40, "temperature": 0.7}, "cuda", common())
    assert model.device == "cuda"
    assert model.batches == [
        ("a is 1,", fit.BATCH),
        ("a is 1,", fit.BATCH),
        ("a is 1,", 5),
        ("a is 2,", 3),
    ]
    assert found["text"].tolist() == sorted(prompts)


def test_readable_keeps_the_rows_that_parse_into_the_codes_and_counts_the_rest():
    frame = pd.DataFrame(
        {
            "age": ["54", "placeholder", "61", "47", "58"],
            "sex": ["1", "0", "7", "1", None],
            "target": ["0", "1", "1", "x", "1"],
        }
    )
    kept, unparsed, outside = common().readable(frame, TINY, pd)
    assert (unparsed, outside) == (3, 1)
    assert kept.to_dict(orient="records") == [{"age": 54.0, "sex": 1, "target": 0}]
    assert str(kept["sex"].dtype) == "int64"


TINY = {
    "columns": [
        {"name": "age", "kind": "whole", "range": [18, 100]},
        {"name": "sex", "kind": "categorical", "codes": [0, 1]},
        {"name": "target", "kind": "label", "codes": [0, 1]},
    ]
}
"""A frame of one measured column, one coded column and the label."""


def test_readable_counts_a_missing_column_as_unparsed_and_reads_no_rows_as_none():
    readable = common().readable
    kept, unparsed, outside = readable(pd.DataFrame({"age": ["54"], "sex": ["1"]}), TINY, pd)
    assert (len(kept), unparsed, outside) == (0, 1, 0)
    kept, unparsed, outside = readable(pd.DataFrame(columns=["age", "sex", "target"]), TINY, pd)
    assert (list(kept.columns), len(kept), unparsed, outside) == (["age", "sex", "target"], 0, 0, 0)


@pytest.mark.parametrize(
    ("rows", "written", "clipped"), [(2, 2, 1), (5, 3, 0)], ids=["surplus", "under"]
)
def test_written_writes_at_most_the_rows_asked_returns_the_dropped_and_logs_the_counts(
    tmp_path, capsys, rows, written, clipped
):
    frame = pd.DataFrame(
        {
            "age": ["54", "61", "47", "x"],
            "sex": ["1", "0", "1", "1"],
            "target": ["0", "1", "1", "1"],
        }
    )
    out = tmp_path / "out.csv"
    dropped = common().written(frame, rows=rows, out=out, schema=TINY, pd=pd, tool="t", unasked=1)
    assert dropped == 1
    assert len(pd.read_csv(out)) == written
    assert capsys.readouterr().err == (
        f"t: drew asked={rows} unasked=1 generated=4 parsed=3 outside_codes=0 "
        f"written={written} clipped={clipped}\n"
    )


@pytest.mark.parametrize(
    ("values", "condition", "kept"),
    [
        (pd.Series([30, 45, 60]), {"range": [40, 60]}, [45, 60]),
        (pd.Series([1, 2, 3]), {"in": [1, 3]}, [1, 3]),
        (pd.Series(["1", "2", "3"]), {"in": [2]}, ["2"]),
        (pd.Series(["1", "2", "3"]), {"range": [2, 3]}, ["2", "3"]),
    ],
    ids=["range", "codes", "string-codes", "string-range"],
)
def test_admitted_compares_each_value_as_a_number_and_keeps_its_own_form(values, condition, kept):
    assert common().admitted(values, condition).tolist() == kept


def test_given_values_draw_each_field_by_its_training_frequency_from_the_seeded_generator():
    fit_script = common()
    train = pd.DataFrame({"a": [1, 1, 1, 2, 9], "b": ["5", "5", "5", "5", "6"]})
    given = {"a": {"in": [1, 2]}, "b": {"range": [5, 6]}}
    drawn = fit_script.given_values(given, train, 4000, np.random.default_rng(0), "t")
    assert [list(row) for row in drawn[:1]] == [["a", "b"]]
    assert all(type(row["a"]) is int and type(row["b"]) is str for row in drawn)
    shares = pd.DataFrame(drawn).value_counts(normalize=True, subset="a")
    assert shares[1] == pytest.approx(0.75, abs=0.03)
    assert fit_script.given_values(given, train, 4000, np.random.default_rng(0), "t") == drawn


def test_given_values_draw_no_row_when_a_condition_admits_no_training_value(capsys):
    train = pd.DataFrame({"a": [1, 2]})
    drawn = common().given_values({"a": {"in": [7]}}, train, 3, np.random.default_rng(0), "t")
    assert drawn == []
    assert (
        capsys.readouterr().err == "t: no training value of a is in {'in': [7]}; no row is asked\n"
    )


def test_each_greats_prompt_names_the_given_columns_with_values_they_admit():
    fit, fit_script = script("great"), common()
    train, request = common_split()
    given = given_of(next(iter(request.quota)), request)
    rows = fit_script.given_values(given, train, 5, np.random.default_rng(0), "great")
    for prompt in (f"{fit._text(row)}," for row in rows):
        pairs = [part.split(" is ") for part in prompt[:-1].split(", ")]
        assert [name for name, _ in pairs] == list(given)
        for name, value in pairs:
            [(kind, bounds)] = given[name].items()
            number = float(value)
            assert bounds[0] <= number <= bounds[1] if kind == "range" else number in bounds


def test_the_ticker_writes_at_most_one_line_per_interval(capsys):
    now = [0.0]
    ticker = common().Ticker("t", 60.0, clock=lambda: now[0])
    for at in (10.0, 61.0, 100.0, 125.0):
        now[0] = at
        ticker.tick(f"at {at:.0f}")
    assert capsys.readouterr().err == "t: at 61\nt: at 125\n"


def test_scalar_reads_numpys_scalars_as_pythons():
    scalar = common().scalar
    assert type(scalar(np.int64(3))) is int
    assert type(scalar(np.str_("3"))) is str
    assert scalar("3") == "3"


def test_realtabformers_seed_input_columns_are_the_frames_first():
    fit = script("realtabformer")
    train, request = common_split()
    found: dict[str, Any] = {**schema(request.frame), "given": list(given_fields(request))}
    encoded = fit._encoded(train, found)
    given = list(given_fields(request))
    assert list(encoded.columns[: len(given)]) == given
    assert sorted(encoded.columns) == sorted(request.frame.columns)
    coded = [c["name"] for c in found["columns"] if "codes" in c]
    assert all(encoded[name].map(type).eq(str).all() for name in coded)


def package_process_data(calls: list[list[str]]) -> Callable[..., tuple[pd.DataFrame, dict]]:
    """REaLTabFormer's `process_data` naming: each column's index zero-filled to the digits of
    the frame's own column count, its kind and name, joined by `___`; each call's columns kept."""

    def process_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        calls.append(list(df.columns))
        digits = len(str(len(df.columns)))
        names = [f"{str(i).zfill(digits)}___CATEGORICAL___{c}" for i, c in enumerate(df.columns)]
        return pd.DataFrame([list(df.iloc[0])], columns=names), {}

    return process_data


def test_realtabformers_seed_is_encoded_at_the_frames_width_once_however_often_it_is_fixed(
    monkeypatch,
):
    fit = script("realtabformer")
    calls: list[list[str]] = []
    sampler = SimpleNamespace(process_data=package_process_data(calls))
    monkeypatch.setitem(sys.modules, "realtabformer.rtf_sampler", sampler)
    monkeypatch.setitem(
        sys.modules, "realtabformer.data_utils", SimpleNamespace(SPECIAL_COL_SEP="___")
    )
    fit._widened(12)
    fit._widened(12)
    processed, _ = sampler.process_data(pd.DataFrame({"sex": ["1"], "age": ["5"]}))
    assert list(processed.columns) == ["00___CATEGORICAL___sex", "01___CATEGORICAL___age"]
    assert processed.iloc[0].tolist() == ["1", "5"]
    assert calls == [["sex", "age", *(f"{fit.PAD}{i}" for i in range(2, 12))]]


class SampleEmptyLimitError(Exception):
    """Stands in for `realtabformer.rtf_exceptions.SampleEmptyLimitError`."""


def test_a_realtabformer_prefix_with_no_valid_batch_gives_no_row_and_a_line(monkeypatch, capsys):
    fit = script("realtabformer")
    errors = SimpleNamespace(SampleEmptyLimitError=SampleEmptyLimitError)
    monkeypatch.setitem(sys.modules, "realtabformer.rtf_exceptions", errors)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "bench" / "common"))

    def sample(**_: object) -> pd.DataFrame:
        raise SampleEmptyLimitError("limit")

    model = SimpleNamespace(columns=["sex", "age"], sample=sample)
    found = fit._sampled(model, 3, {"sex": "1"}, "cuda")
    assert (list(found.columns), len(found)) == (["sex", "age"], 0)
    assert capsys.readouterr().err == "realtabformer: no valid row after {'sex': '1'}: limit\n"
