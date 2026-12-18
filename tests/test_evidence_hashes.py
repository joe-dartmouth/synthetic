"""Every file `docs/EVIDENCE.md` cites by sha256 still holds those bytes under `runs/`.

`runs/` is gitignored and present only on the machine that ran each run, so the gate skips this
and `--evidence` runs it (ADR `tooling/evidence-hash-check`). It reads `runs/` and writes nothing.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from bko.app.runs import _PER_ARM as PER_ARM_NAME
from bko.app.runs import ROLES
from tests._evidence import citations, sha256_of, verdict


pytestmark = [pytest.mark.evidence, pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[1]


def _is_role(name: str) -> bool:
    return name in ROLES or PER_ARM_NAME.fullmatch(name) is not None


def test_every_cited_file_holds_its_sha256() -> None:
    digest = cache(sha256_of)
    runs = ROOT / "runs"
    found = citations((ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8"))
    verdicts = [(c, verdict(runs, c, _is_role, digest)) for c in found]
    mismatched = [f"{c.entry} {c.name} {c.sha256}" for c, v in verdicts if v == "mismatch"]
    assert not mismatched, "cited files whose bytes no candidate holds:\n" + "\n".join(mismatched)
    assert any(v == "verified" for _, v in verdicts), "no citation was verified"
