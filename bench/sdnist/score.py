"""Score one deidentified CSV under SDNist 2.3.0 and write the report's numbers as one JSON object.

`python bench/sdnist/score.py --data D.csv --target MA --data-root R --out O.json` runs
`python -m sdnist.report D.csv MA --data-root R` with this interpreter, in a temporary working
directory, under `REPORT_TIMEOUT_SECONDS`, and with only `PASSED` of the environment plus
`BROWSER=true`, so the report it writes under `reports/` and the browser it opens leave nothing
behind and no credential reaches it. It then writes to O.json every numeric leaf of the report's
`report.json` reached through objects only, keyed by its dotted path and sorted; arrays are
skipped, and a boolean is not a number. `R` must hold the extracted data bundle, so SDNist finds
its target there and downloads nothing. The script exits 1, naming the problem on stderr, when
SDNist fails or runs past its timeout, writes no single `report.json`, or the report holds a
non-finite or overflowing number, no numeric leaf, or two leaves on one dotted path. It runs in
`bench/sdnist/.venv` (`make sdnist-env`) under Python 3.11, imports the standard library alone
and no `bko` (ADR `tooling/benchmark-tools-outside-the-lock`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path


REPORT_TIMEOUT_SECONDS = 3300.0
"""The longest SDNist's report may run: below `bko.evaluate.bench_runner.TIMEOUT_SECONDS`, so
the script names a slow report before the reading stops it."""

PASSED = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
"""The variables of this process's environment SDNist's report gets."""


def parser() -> argparse.ArgumentParser:
    """The script's arguments."""
    found = argparse.ArgumentParser(description=__doc__)
    found.add_argument("--data", type=Path, required=True, help="the deidentified CSV")
    found.add_argument("--target", required=True, help="the SDNist target: MA, TX or NATIONAL")
    found.add_argument("--data-root", type=Path, required=True, help="the extracted data bundle")
    found.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    return found


def leaves(node: object, prefix: str = "") -> dict[str, float]:
    """Every numeric leaf of `node` reached through objects only, by its dotted path.

    Raises:
        ValueError: If a leaf is a non-finite or overflowing number, or two leaves share a path.
    """
    found: dict[str, float] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            for path, number in leaves(value, f"{prefix}{key}.").items():
                if path in found:
                    msg = f"the report holds two leaves at {path}"
                    raise ValueError(msg)
                found[path] = number
    elif isinstance(node, int | float) and not isinstance(node, bool):
        path = prefix.removesuffix(".")
        try:
            finite = math.isfinite(node)
        except OverflowError:
            finite = False
        if not finite:
            msg = f"the report's {path} is {node}, not a finite number"
            raise ValueError(msg)
        found[path] = node
    return found


def report(data: Path, target: str, data_root: Path) -> dict[str, object]:
    """The `report.json` SDNist writes for `data` against `target` over `data_root`.

    Raises:
        ValueError: If SDNist exits non-zero, runs past `REPORT_TIMEOUT_SECONDS` or writes other
            than one `report.json`.
    """
    env = {name: os.environ[name] for name in PASSED if name in os.environ} | {"BROWSER": "true"}
    with tempfile.TemporaryDirectory() as work:
        try:
            done = _run(data, target, data_root, cwd=work, env=env)
        except subprocess.TimeoutExpired as exc:
            msg = f"sdnist.report ran longer than {REPORT_TIMEOUT_SECONDS:g} s"
            raise ValueError(msg) from exc
        if done.returncode != 0:
            msg = f"sdnist.report exited {done.returncode}:\n{done.stdout}\n{done.stderr}"
            raise ValueError(msg)
        written = sorted(Path(work).glob("reports/*/report.json"))
        if len(written) != 1:
            msg = f"sdnist.report wrote {len(written)} report.json files, not one:\n{done.stdout}"
            raise ValueError(msg)
        return json.loads(written[0].read_text(encoding="utf-8"))


def _run(
    data: Path, target: str, data_root: Path, *, cwd: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run SDNist's report in `cwd` under `env`, its output captured as text."""
    return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            sys.executable,
            "-m",
            "sdnist.report",
            str(data.resolve()),
            target,
            "--data-root",
            str(data_root.resolve()),
        ],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=REPORT_TIMEOUT_SECONDS,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Score the CSV the arguments name and write the JSON; return the exit code."""
    args = parser().parse_args(argv)
    try:
        found = leaves(report(args.data, args.target, args.data_root))
    except (ValueError, OverflowError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    if not found:
        sys.stderr.write("the report holds no numeric leaf\n")
        return 1
    args.out.write_text(json.dumps(found, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
