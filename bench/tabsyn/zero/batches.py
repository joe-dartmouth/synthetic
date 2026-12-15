"""`zero.iter_batches`: consecutive slices of a sequence."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def iter_batches(data: Any, batch_size: int) -> Iterator[Any]:
    """Consecutive slices of `data` of at most `batch_size` rows, in order."""
    for start in range(0, len(data), batch_size):
        yield data[start : start + batch_size]
