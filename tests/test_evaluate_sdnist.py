"""`bench/sdnist/score.py` read by `ast`: the gate never imports SDNist or runs the script."""

from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "sdnist" / "score.py"


def test_the_sdnist_script_parses_under_python_311():
    ast.parse(SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 11))


def test_the_sdnist_script_imports_no_bko():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    modules = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    modules |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "subprocess" in modules, "the scan found no import of the script's runner"
    assert not any(module == "bko" or module.startswith("bko.") for module in modules), modules
