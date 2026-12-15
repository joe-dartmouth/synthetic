"""`zero.hardware`: the visible GPUs."""

from __future__ import annotations

from typing import Any

import torch


def get_gpus_info() -> dict[str, Any]:
    """Each visible GPU's name, under `devices`."""
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return {"devices": [{"name": torch.cuda.get_device_name(i)} for i in range(count)]}
