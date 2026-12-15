"""Every weights pin a comparator outside the lock loads (`bko.baselines.bench_weights`)."""

from __future__ import annotations

import logging
import re
from dataclasses import replace

import pytest

from bko.baselines.bench_weights import TABPFN_3_5, WEIGHTS, present
from bko.datasets.sources import Agreement
from tests._bench_fixtures import WEIGHTS as DATA
from tests._bench_fixtures import opener, weights


URL = re.compile(r"https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/([0-9a-f]{40})/(.+)")
"""A Hugging Face file at a 40-hex revision: the bytes behind it cannot move."""

PICKLED = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")
"""Suffixes of files that unpickle when loaded, so loading one can run code."""


@pytest.mark.parametrize("source", WEIGHTS, ids=lambda source: source.name)
def test_each_pin_is_a_file_at_a_40_hex_revision(source):
    found = URL.fullmatch(source.url)
    assert found is not None
    assert found.group(2) == source.filename


@pytest.mark.parametrize("source", WEIGHTS, ids=lambda source: source.name)
def test_no_pin_is_a_pickle(source):
    assert not source.filename.endswith(PICKLED)


@pytest.mark.parametrize("source", WEIGHTS, ids=lambda source: source.name)
def test_each_pin_has_a_lowercase_sha256_and_a_size(source):
    assert re.fullmatch(r"[0-9a-f]{64}", source.sha256)
    assert source.size > 0


def test_tabpfn_keeps_its_published_file_name_and_its_licence():
    assert TABPFN_3_5.filename == "tabpfn-v3.5-20260909.safetensors"
    assert TABPFN_3_5.agreement is not None
    assert TABPFN_3_5.agreement.sending is None


def test_pins_are_unique():
    assert len({source.name for source in WEIGHTS}) == len(WEIGHTS)


def test_a_present_file_carries_its_record_entry(tmp_path):
    path, entry = present(weights(), tmp_path, opener(DATA))
    assert path.read_bytes() == DATA
    assert entry == {
        "source": "fake-weights",
        "revision": "0123abcd",
        "file": "model.bin",
        "sha256": weights().sha256,
    }


def test_a_url_without_a_revision_records_none(tmp_path):
    source = replace(weights(), url="https://example.org/model.bin")
    _, entry = present(source, tmp_path, opener(DATA))
    assert entry["revision"] is None


def test_a_licensed_file_logs_its_licence(tmp_path, caplog):
    source = replace(weights(), agreement=Agreement("A Licence v1"))
    with caplog.at_level(logging.INFO, logger="bko.baselines.bench_weights"):
        present(source, tmp_path, opener(DATA))
        present(weights(), tmp_path / "other", opener(DATA))
    assert [record.getMessage() for record in caplog.records] == [
        "weights source=fake-weights file=model.bin licence='A Licence v1'"
    ]
