"""`zero.random`: the global generators' state, read and restored."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def get_state() -> dict[str, Any]:
    """The state of Python's, NumPy's and torch's global generators."""
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }


def set_state(state: dict[str, Any]) -> None:
    """Restore the generators `get_state` read."""
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
