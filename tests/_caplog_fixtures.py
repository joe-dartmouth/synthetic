"""A stand-in for pytest's `caplog` that a golden file's builder uses outside a test."""

from __future__ import annotations

import logging


class Records(logging.Handler):
    """The part of pytest's `caplog` a run folder's builder uses, as a root-logger handler."""

    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def set_level(self, level: int) -> None:
        logging.getLogger().setLevel(level)

    def clear(self) -> None:
        self.records.clear()
