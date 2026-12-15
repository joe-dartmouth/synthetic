"""What every comparator's `fit.py` shares: its command line and the provenance file it writes.

It uses the standard library alone, so each tool's environment runs it as it is, and it imports
nothing of `bko`. The parent, `bko.baselines.bench`, builds the command line `parser` reads and
reads the file `write_provenance` writes; a fit on torch seeds it and fixes its algorithms through
`deterministic` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import random
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any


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
    found.add_argument("--device", choices=("cpu", "cuda"))
    found.add_argument("--parameters")
    found.add_argument("--weights", action="append", default=[])
    found.add_argument("--work")
    found.add_argument("--provenance")
    return found


def write_provenance(
    path: Path,
    *,
    device: str,
    implementation: str,
    packages: Sequence[str],
    torch: Any = None,
) -> None:
    """Write a fit's implementation, environment digest, device, hardware and versions to `path`.

    The digest is the sha256 of every installed distribution's `name==version`, sorted, one per
    line; the versions are Python's and each of `packages`'. With `torch`, the module the fit ran
    under, `torch` is its version, and on `cuda` `gpu` is device 0's name, `cuda` the CUDA version
    the wheel was built for and `driver` the version `nvidia-smi` reports; each is null otherwise.
    """
    installed = sorted(
        f"{dist.metadata['Name'].lower()}=={dist.version}" for dist in metadata.distributions()
    )
    on_gpu = torch is not None and device == "cuda"
    record = {
        "implementation": implementation,
        "freeze_sha256": hashlib.sha256("\n".join(installed).encode()).hexdigest(),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "driver": driver() if on_gpu else None,
        "cuda": torch.version.cuda if on_gpu else None,
        "torch": None if torch is None else str(torch.__version__),
        "versions": {"python": platform.python_version()}
        | {name: metadata.version(name) for name in packages},
    }
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def driver() -> str | None:
    """GPU 0's driver version as `nvidia-smi` reports it; None when it cannot be read."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],  # ruff: ignore[start-process-with-partial-path]
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = done.stdout.strip()
    return found if done.returncode == 0 and found else None


def deterministic(torch: Any, seed: int) -> None:
    """Seed `torch`, NumPy's global generator and `random`, and fix torch's algorithms.

    Deterministic algorithms on and cuDNN's benchmark off make one seed on one device, driver and
    wheel give one set of bytes (ADR `tooling/out-of-lock-comparator-arms`, Device).
    """
    random.seed(seed)
    importlib.import_module("numpy").random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
