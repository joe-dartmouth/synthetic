"""Each comparator outside the lock: its `bench/<tool>/` files, its Make pair and its lint entry.

The gate never imports a comparator (ADR `tooling/out-of-lock-comparator-arms`), so these tests
read the files: each `BENCH` tool holds its README, requirements, script and real test, tracked;
`make <tool>-env` builds a hashed environment on uv's managed Python 3.12, refusing an existing one
on another interpreter, cloning
`upstream.lock`'s https:// commit where the tool has one into a clean tree; `make <tool>-test`
refuses with exit 2 without the environment; `ruff.toml` lints its script at Python 3.12; `fit.py`
and `bench/common/`'s scripts parse under Python 3.12's grammar and import no `bko`; and the
shared parser takes exactly the flags the runner writes.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

from bko.baselines.bench import BENCH
from bko.evaluate.bench_classifier import TOOL
from tests._corpus import REPO_ROOT
from tests.test_repo_gate import _recipe, makefile_text, tracked_files


TOOLS = sorted(spec.tool for spec in BENCH.values())

CLASSIFIERS = (TOOL,)
"""The classifiers outside the lock, each run as `bench/<tool>/predict.py`
(`bko.evaluate.bench_classifier`)."""

CLASSIFIER_FILES = ("README.md", "requirements.in", "requirements.txt", "predict.py")
"""What every classifier's directory holds; its real test is `tests/test_predict.py`."""

FILES = ("README.md", "requirements.in", "requirements.txt", "fit.py", "tests/test_fit.py")
"""What every comparator's directory holds; `upstream.lock` joins them for a cloned tool."""

UPSTREAM = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+ [0-9a-f]{40}\n")
"""`upstream.lock`'s one line: the repository's URL and the commit, 40 hex digits."""


def test_every_fit_script_is_a_bench_tool():
    scripts = {
        name.split("/")[1] for name in tracked_files() if re.fullmatch(r"bench/[^/]+/fit\.py", name)
    }
    assert scripts == set(TOOLS)


@pytest.mark.parametrize("tool", TOOLS)
def test_each_tool_holds_its_files(tool):
    tracked = set(tracked_files())
    missing = [name for name in FILES if f"bench/{tool}/{name}" not in tracked]
    assert missing == [], f"bench/{tool}/ lacks {missing}; stage new files"


@pytest.mark.parametrize("tool", CLASSIFIERS)
def test_each_classifier_holds_its_files(tool):
    tracked = set(tracked_files())
    names = (*CLASSIFIER_FILES, "tests/test_predict.py")
    missing = [name for name in names if f"bench/{tool}/{name}" not in tracked]
    assert missing == [], f"bench/{tool}/ lacks {missing}; stage new files"


@pytest.mark.parametrize("tool", [*TOOLS, *CLASSIFIERS])
def test_each_tool_has_a_make_pair(tool):
    managed, venv, sync, *clone = _recipe(f"{tool}-env")
    assert managed == f"$(call require-managed,{tool})"
    assert venv.split() == [
        "uv", "venv", "--allow-existing", "--managed-python", "--python", "3.12",
        f"bench/{tool}/.venv",
    ]  # fmt: skip
    assert sync.split() == [
        "uv",
        "pip",
        "sync",
        "--python",
        f"bench/{tool}/.venv/bin/python",
        "--require-hashes",
        "--only-binary",
        ":all:",
        f"bench/{tool}/requirements.txt",
    ]
    lock = REPO_ROOT / "bench" / tool / "upstream.lock"
    if lock.exists():
        assert UPSTREAM.fullmatch(lock.read_text(encoding="utf-8"))
        assert clone == [f"$(call clone-upstream,{tool})"]
    else:
        assert clone == []
    requirements = (REPO_ROOT / "bench" / tool / "requirements.txt").read_text(encoding="utf-8")
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==\S+ \\$", requirements, flags=re.MULTILINE)
    assert pins
    assert requirements.count("--hash=sha256:") >= len(pins)
    guard, run = _recipe(f"{tool}-test")
    assert f"make {tool}-env" in guard
    assert "exit 2" in guard
    assert run == (
        f"uv run --no-sync python -m pytest bench/{tool}/tests -q -p no:cacheprovider --no-cov"
    )
    phony = next(line for line in makefile_text().splitlines() if line.startswith(".PHONY:"))
    assert {f"{tool}-env", f"{tool}-test"} <= set(phony.split()[1:])


def test_an_existing_environment_off_uvs_managed_python_is_refused():
    """`--allow-existing` keeps any `.venv`, so the recipe first reads its interpreter's home."""
    text = makefile_text()
    start = text.index("define require-managed")
    body = text[start : text.index("endef", start)]
    assert "bench/$(1)/.venv/pyvenv.cfg" in body
    assert 'managed="$$(uv python dir)"' in body
    assert "sed -n 's/^home = //p'" in body
    assert 'case "$$home" in "$$managed"/*) ;;' in body
    assert "exit 1" in body


def test_the_clone_checks_the_url_origin_commit_and_a_clean_tree():
    """The clone refuses a bad URL, origin, commit or tree, and fetches a missing commit.

    A URL that is not https://, an existing clone of another origin, a HEAD other than the locked
    commit and a tree holding files the commit does not are refused.
    """
    text = makefile_text()
    start = text.index("define clone-upstream")
    body = text[start : text.index("endef", start)]
    assert "upstream.lock" in body
    assert 'case "$$url" in https://*) ;;' in body
    assert '"$$(git -C $$up remote get-url origin)" = "$$url"' in body
    assert 'git -C $$up fetch --quiet origin "$$commit"' in body
    assert "checkout --quiet --detach" in body
    assert '"$$(git -C $$up rev-parse HEAD)" = "$$commit"' in body
    assert "status --porcelain --untracked-files=all" in body
    assert "exit 1" in body


FLAG = re.compile(r"--[a-z]+")


def _parser_flags() -> set[str]:
    """The flags `bench/common/fit_script.py`'s `parser` adds, read from its source."""
    source = (REPO_ROOT / "bench" / "common" / "fit_script.py").read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 12))
    [function] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parser"]
    return {
        node.args[0].value
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }


def _runner_flags() -> set[str]:
    """The flags `bko.baselines.bench` writes into a fit's or a probe's command line."""
    source = (REPO_ROOT / "src" / "bko" / "baselines" / "bench.py").read_text(encoding="utf-8")
    return {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and FLAG.fullmatch(node.value)
    }


def test_the_fit_scripts_parser_takes_the_flags_the_runner_writes():
    assert _parser_flags() == _runner_flags()


@pytest.mark.parametrize("tool", TOOLS)
def test_each_fit_script_reads_the_shared_parser(tool):
    source = (REPO_ROOT / "bench" / tool / "fit.py").read_text(encoding="utf-8")
    assert "fit_script.parser(" in source
    assert "def _parser" not in source


def test_the_shared_scripts_parse_import_no_bko_and_have_a_readme():
    tracked = set(tracked_files())
    assert "bench/common/README.md" in tracked
    for name in ("session.py", "fit_script.py"):
        assert f"bench/common/{name}" in tracked
        source = (REPO_ROOT / "bench" / "common" / name).read_text(encoding="utf-8")
        assert not _bko_imports(ast.parse(source, feature_version=(3, 12)))


@pytest.mark.parametrize("tool", [*TOOLS, *CLASSIFIERS])
def test_each_tool_is_linted_at_python_312(tool):
    config = tomllib.loads((REPO_ROOT / "ruff.toml").read_text(encoding="utf-8"))
    assert config["per-file-target-version"][f"bench/{tool}/**"] == "py312"


@pytest.mark.parametrize("tool", [*TOOLS, *CLASSIFIERS])
def test_each_tools_own_modules_parse_and_import_no_bko(tool):
    """Every tracked module of `bench/<tool>/` but its tests, which run in the lock: the script
    and any tool-local package beside it, such as TabSyn's `zero/`."""
    owned = [
        path
        for path in tracked_files()
        if path.startswith(f"bench/{tool}/")
        and path.endswith(".py")
        and not path.startswith(f"bench/{tool}/tests/")
    ]
    assert owned
    for path in owned:
        source = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert not _bko_imports(ast.parse(source, feature_version=(3, 12))), path


def _bko_imports(tree: ast.Module) -> set[str]:
    """The `bko` modules `tree` imports, by statement or by a module-name string."""
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"bko(\.\w+)*", node.value)
        ):
            imported.add(node.value)
    return {name for name in imported if name == "bko" or name.startswith("bko.")}


def _flags(path: Path, function: str) -> set[str]:
    """The `--flag` string constants in `path`'s function `function`, or `Class.method`."""
    tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 12))
    for name in function.split("."):
        assert isinstance(tree, ast.Module | ast.ClassDef)
        [tree] = [
            n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and FLAG.fullmatch(node.value)
    }


@pytest.mark.parametrize("tool", CLASSIFIERS)
def test_each_classifier_parses_imports_no_bko_and_takes_the_flags_the_estimator_writes(tool):
    script = REPO_ROOT / "bench" / tool / "predict.py"
    assert not _bko_imports(ast.parse(script.read_text(encoding="utf-8"), feature_version=(3, 12)))
    estimator = REPO_ROOT / "src" / "bko" / "evaluate" / "bench_classifier.py"
    written = _flags(estimator, "BenchClassifier._predict")
    written |= _flags(estimator, "BenchClassifier._argv")
    assert _flags(script, "parser") == written
