"""What every comparator's `fit.py` shares: its command line, its upstream check and provenance.

It uses the standard library alone, so each tool's environment runs it as it is, and it imports
nothing of `bko`; the draw helpers take the tool's pandas as a parameter. The parent,
`bko.baselines.bench`, builds the command line `parser` reads and reads the file
`write_provenance` writes; a fit on torch seeds it and fixes its algorithms and precision through
`deterministic`. A tool that conditions on given values draws them through `given_values` and
writes each draw through `written` (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any


DERIVED = ":(exclude,glob)**/__pycache__/**"
"""The bytecode Python writes beside the upstream sources it imports, which `upstream_commit`
ignores."""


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
    settings: Mapping[str, object] | None = None,
) -> None:
    """Write a fit's implementation, environment digest, device, hardware and versions to `path`.

    The digest is the sha256 of every installed distribution's `name==version`, sorted, one per
    line; the versions are Python's and each of `packages`'. With `torch`, the module the fit ran
    under, `torch` is its version, and on `cuda` `gpu` is device 0's name, `cuda` the CUDA version
    the wheel was built for and `driver` the version `nvidia-smi` reports; each is null otherwise.
    `settings` holds what the fit ran under beyond its spec's parameters: with `torch`, whether
    TF32 was on for matrix products and cuDNN, then the tool's own `settings`.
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
        "settings": _precision(torch) | dict(settings or {}),
    }
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def _precision(torch: Any) -> dict[str, object]:
    """Whether `torch` runs matrix products and cuDNN under TF32; nothing without torch."""
    if torch is None:
        return {}
    return {
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def driver() -> str | None:
    """GPU 0's driver version as `nvidia-smi` reports it; None when it cannot be read.

    When it cannot, one stderr line says why, which the parent keeps in the fit's log.
    """
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],  # ruff: ignore[start-process-with-partial-path]
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        progress("driver", f"nvidia-smi did not run: {exc}")
        return None
    found = done.stdout.strip()
    if done.returncode != 0 or not found:
        progress(
            "driver", f"nvidia-smi exited {done.returncode} with {found!r}: {done.stderr.strip()}"
        )
        return None
    return found


def cuda_seen(torch: Any, tool: str) -> bool:
    """Whether `torch` sees a CUDA device; when it does not, one stderr line says what it is.

    The line names torch's version, the CUDA version its wheel was built for and
    `torch.cuda.is_available()`, which `--probe`'s parent shows in its refusal.
    """
    if torch.cuda.is_available():
        return True
    built = f"torch {torch.__version__}, built for CUDA {torch.version.cuda}"
    progress(tool, f"{built}, torch.cuda.is_available() is False")
    return False


def progress(tool: str, line: str) -> None:
    """Write `<tool>: <line>` to stderr at once, which the parent keeps in the fit's log."""
    sys.stderr.write(f"{tool}: {line}\n")
    sys.stderr.flush()


def deterministic(torch: Any, np: Any, seed: int) -> None:
    """Seed `torch`, NumPy's global generator and `random`; fix torch's algorithms and precision.

    Deterministic algorithms on and cuDNN's benchmark off make one seed on one device, driver and
    wheel give one set of bytes. TF32 is on for matrix products and cuDNN's convolutions: it runs
    float32 work on the tensor cores at a 10-bit mantissa, as fixed per seed as float32 is (ADR
    `tooling/out-of-lock-comparator-arms`, Device).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def upstream_commit(here: Path, tool: str) -> str:
    """`here/upstream`'s commit, refused unless it is `here/upstream.lock`'s and the tree clean.

    Clean means `git status` lists no modified, staged or untracked file but bytecode, so no file
    beside the locked sources is imported from `upstream/`. Each refusal names `make <tool>-env`.

    Raises:
        SystemExit: If the checkout is at another commit, holds a file its commit does not, or
            `git` fails.
    """
    upstream = here / "upstream"
    url, commit = (here / "upstream.lock").read_text(encoding="utf-8").split()
    head = _git(upstream, "rev-parse", "HEAD")
    if head != commit:
        msg = f"{upstream} is at {head}, not {commit}; run make {tool}-env"
        raise SystemExit(msg)
    changed = _git(upstream, "status", "--porcelain", "--untracked-files=all", "--", ".", DERIVED)
    if changed:
        msg = f"{upstream} holds files its commit does not:\n{changed}\nrun make {tool}-env"
        raise SystemExit(msg)
    return f"{url}@{commit}"


def _git(upstream: Path, *argv: str) -> str:
    """`git -C upstream <argv>`'s stripped stdout; its failure ends the script."""
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        ["git", "-C", str(upstream), *argv],  # ruff: ignore[start-process-with-partial-path]
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        msg = f"git -C {upstream} {' '.join(argv)} exited {done.returncode}: {done.stderr}"
        raise SystemExit(msg)
    return done.stdout.strip()


class Ticker:
    """Writes a tool's progress line at most once per `seconds`, so a long loop shows it runs."""

    def __init__(
        self, tool: str, seconds: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Start the interval at `clock()`'s reading now."""
        self.tool, self.seconds, self.clock = tool, seconds, clock
        self.last = clock()

    def tick(self, line: str) -> None:
        """Write `line` through `progress` once `seconds` have passed since the last one."""
        now = self.clock()
        if now - self.last >= self.seconds:
            progress(self.tool, line)
            self.last = now


def scalar(value: Any) -> Any:
    """`value` as the Python scalar its training text writes: NumPy's as `item()` gives it."""
    return value.item() if hasattr(value, "item") else value


def admitted(values: Any, condition: Mapping[str, list[float]]) -> Any:
    """The training `values` a condition admits: those in its codes, or within its range.

    Each value is compared as a float, so a column of codes held as strings is read as its codes.
    """
    [(kind, bounds)] = condition.items()
    numbers = values.astype("float64")
    if kind == "range":
        low, high = bounds
        return values[(numbers >= low) & (numbers <= high)]
    return values[numbers.isin(bounds)]


def given_values(
    given: Mapping[str, Mapping[str, list[float]]], train: Any, rows: int, rng: Any, tool: str
) -> list[dict[str, Any]]:
    """Per asked row, one value of each given field, drawn among the training values it admits.

    Each value is drawn by its training frequency from `rng`, row by row, field by field. When a
    condition admits no training value, no row is drawn, since the model has never read one there,
    and one stderr line names the condition.
    """
    choices: dict[str, Any] = {}
    for name, condition in given.items():
        values = admitted(train[name], condition)
        if values.empty:
            progress(tool, f"no training value of {name} is in {dict(condition)}; no row is asked")
            return []
        choices[name] = values.to_numpy()
    return [
        {name: scalar(values[rng.integers(len(values))]) for name, values in choices.items()}
        for _ in range(rows)
    ]


def readable(frame: Any, schema: Mapping[str, Any], pd: Any) -> tuple[Any, int, int]:
    """`frame`'s rows that parse into the schema's columns and codes, and the counts of the rest.

    Returns:
        The kept rows, each coded column as int64; the rows with a value that is not a number or
        is missing, a column absent counting as missing; and the rows that parse with a code
        outside its column's codes.
    """
    columns = [column["name"] for column in schema["columns"]]
    values = frame.reindex(columns=columns).apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    )
    parsed = values.notna().all(axis="columns")
    inside = parsed.copy()
    for column in schema["columns"]:
        if "codes" in column:
            inside &= values[column["name"]].isin(column["codes"])
    kept = values.loc[inside].reset_index(drop=True)
    for column in schema["columns"]:
        if "codes" in column:
            kept[column["name"]] = kept[column["name"]].astype("int64")
    return kept, int((~parsed).sum()), int((parsed & ~inside).sum())


def written(
    frame: Any,
    *,
    rows: int,
    out: Path,
    schema: Mapping[str, Any],
    pd: Any,
    tool: str,
    unasked: int = 0,
) -> int:
    """Write `frame`'s readable rows, at most `rows`, to `out`; return the rows dropped.

    A dropped row is one the tool generated and `readable` refused. One stderr line gives the
    draw's counts: the rows asked, those never asked of the tool because no prompt or prefix was
    built for them (`unasked`), those it generated, parsed and wrote, those outside the codes, and
    any readable surplus past `rows` that is not written.
    """
    kept, unparsed, outside = readable(frame, schema, pd)
    kept.head(rows).to_csv(out, index=False)
    progress(
        tool,
        f"drew asked={rows} unasked={unasked} generated={len(frame)} "
        f"parsed={len(frame) - unparsed} outside_codes={outside} "
        f"written={min(rows, len(kept))} clipped={max(0, len(kept) - rows)}",
    )
    return unparsed + outside
