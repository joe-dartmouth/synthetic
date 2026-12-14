"""What every comparator's `fit.py` shares: its command line and the provenance file it writes.

It uses the standard library alone, so each tool's environment runs it as it is, and it imports
nothing of `bko`. The parent, `bko.baselines.bench`, builds the command line `parser` reads and
reads the file `write_provenance` writes (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path


def parser(description: str | None) -> argparse.ArgumentParser:
    """The command line every `fit.py` takes.

    `--probe` alone asks whether the environment's torch sees CUDA; otherwise `--train`,
    `--schema`, `--seed`, `--device`, `--parameters`, `--work` and `--provenance` name the fit's
    inputs and outputs, and `--weights`, repeated, each pinned weights file the parent verified.
    """
    found = argparse.ArgumentParser(description=description)
    found.add_argument("--probe", action="store_true")
    found.add_argument("--train")
    found.add_argument("--schema")
    found.add_argument("--seed", type=int)
    found.add_argument("--device", choices=("cpu",))
    found.add_argument("--parameters")
    found.add_argument("--weights", action="append", default=[])
    found.add_argument("--work")
    found.add_argument("--provenance")
    return found


def write_provenance(
    path: Path, *, device: str, implementation: str, packages: Sequence[str]
) -> None:
    """Write a CPU fit's implementation, environment digest, device and versions to `path`.

    The digest is the sha256 of every installed distribution's `name==version`, sorted, one per
    line; the versions are Python's and each of `packages`'.
    """
    installed = sorted(
        f"{dist.metadata['Name'].lower()}=={dist.version}" for dist in metadata.distributions()
    )
    record = {
        "implementation": implementation,
        "freeze_sha256": hashlib.sha256("\n".join(installed).encode()).hexdigest(),
        "device": device,
        "gpu": None,
        "driver": None,
        "cuda": None,
        "torch": None,
        "versions": {"python": platform.python_version()}
        | {name: metadata.version(name) for name in packages},
    }
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
