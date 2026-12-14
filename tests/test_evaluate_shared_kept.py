"""`shared` reads each kept arm's fill from the folder's `fills.jsonl`, as `rows` does.

A comparator outside the lock is never fit again: a bench arm with no kept fill exits 3
(ADR `tooling/out-of-lock-comparator-arms`, `rows` and `shared`).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Unpack

import pytest

from bko.baselines import bench as bench_module
from bko.baselines.request import Method
from bko.evaluate.__main__ import main
from bko.evaluate.run_folder import KEPT_FILLS
from tests._evaluate_fixtures import FAST_ARMS
from tests.test_evaluate_fill_store import (
    BENCH_CART,
    HoldoutSpy,
    cart_kind,
    drop_holdout,
    fitting,
    scored,
)
from tests.test_evaluate_rows import Kind, stored
from tests.test_evaluate_shared import rescorer


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def shared(tmp_path: Path, folder: Path, **kind: Unpack[Kind]) -> tuple[int, str]:
    """Run `shared` over `folder`; return its exit code and stdout."""
    argv = ["shared", "--folder", str(folder), "--data-dir", str(tmp_path / "data")]
    out = io.StringIO()
    code = main(argv, context=rescorer(**kind), out=out)
    return code, out.getvalue()


def test_shared_reads_every_kept_fill_and_fits_none_again(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    caplog.clear()
    code, text = shared(tmp_path, folder, **cart_kind(fitting))
    assert code == 0
    assert text
    assert any(m.startswith(f"shared fills path={folder / KEPT_FILLS} ") for m in caplog.messages)
    for holdout in (0, 1):
        for arm in ("cart", "cart-replica"):
            assert f"shared source holdout={holdout} arm={arm} from=kept" in caplog.messages
    assert "shared fills used kept=4 drawn=0 unused=0" in caplog.messages


def test_shared_gives_the_scores_it_gives_by_drawing(tmp_path, caplog):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    kept = shared(tmp_path, folder, **cart_kind(fitting))
    (folder / KEPT_FILLS).unlink()
    spy = HoldoutSpy(FAST_ARMS["cart"])
    drawn = shared(tmp_path, folder, **cart_kind(spy))
    assert sorted(set(spy.holdouts)) == [0, 1]
    assert kept == drawn


def test_shared_never_fits_a_bench_arm(tmp_path, caplog, monkeypatch):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    drop_holdout(folder, 1, "cart-replica")
    monkeypatch.setattr(bench_module, "BENCH", {Method.CART: BENCH_CART})
    caplog.clear()
    caplog.set_level(logging.INFO)
    assert shared(tmp_path, folder, **cart_kind(fitting)) == (3, "")
    (found,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert found == (
        "holdout 1's cart-replica is a comparator outside the lock with no kept fill in"
        f" {folder / KEPT_FILLS}; shared never fits one"
    )


def test_a_bench_arms_kept_fill_is_read_and_never_fit(tmp_path, caplog, monkeypatch):
    folder = scored(tmp_path, caplog, cart_kind(FAST_ARMS["cart"]))
    monkeypatch.setattr(bench_module, "BENCH", {Method.CART: BENCH_CART})
    caplog.clear()
    assert shared(tmp_path, folder, **cart_kind(fitting))[0] == 0
    assert stored(tmp_path, folder, **cart_kind(fitting))[0] == 0
    for holdout in (0, 1):
        for command in ("shared", "rows"):
            assert f"{command} source holdout={holdout} arm=cart from=kept" in caplog.messages
