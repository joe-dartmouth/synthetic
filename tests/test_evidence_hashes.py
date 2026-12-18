"""Every file a Runs cell of `docs/EVIDENCE.md` cites by sha256 still holds those bytes.

`runs/` is gitignored and present only on the machine that ran each run, so the gate skips this
and `--evidence` runs it (ADR `tooling/evidence-hash-check`). It reads `runs/` and `scratchpad/`
and writes nothing.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from tests._evidence import candidates, citations, folder_index, sha256_of, verdict


pytestmark = [pytest.mark.evidence, pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[1]


def test_every_cited_file_holds_its_sha256() -> None:
    runs = ROOT / "runs"
    assert runs.is_dir(), f"{runs} is absent: the check needs the machine that ran the runs"
    digest = cache(sha256_of)
    found = citations((ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8"))
    index = folder_index(runs)
    verdicts = [(c, verdict(runs, c, digest, index)) for c in found]
    mismatched = [
        f"{c.entry} {c.name} {c.sha256} ids={sorted(c.ids)} held="
        + (", ".join(f"{path}={digest(path)}" for path in candidates(runs, c, index)) or "none")
        for c, v in verdicts
        if v == "mismatch"
    ]
    assert not mismatched, "cited files whose bytes no candidate holds:\n" + "\n".join(mismatched)
    assert any(v == "verified" for _, v in verdicts), "no citation was verified"
