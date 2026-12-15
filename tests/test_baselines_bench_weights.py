"""Every weights pin a comparator outside the lock loads (`bko.baselines.bench_weights`)."""

from __future__ import annotations

import logging
import re
from dataclasses import replace

import pytest

from bko.baselines.bench_weights import GPT2_MEDIUM, TABPFN_3_5, WEIGHTS, present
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


def test_each_file_logs_its_sha256_and_any_licence_once_present(tmp_path, caplog):
    source = replace(weights(), agreement=Agreement("A Licence v1"))
    with caplog.at_level(logging.INFO, logger="bko.baselines.bench_weights"):
        present(source, tmp_path, opener(DATA))
        present(weights(), tmp_path / "other", opener(DATA))
    sha256 = weights().sha256
    assert [record.getMessage() for record in caplog.records] == [
        f"weights source=fake-weights file=model.bin sha256={sha256} licence='A Licence v1'",
        f"weights source=fake-weights file=model.bin sha256={sha256} licence=None",
    ]


GPT2_MEDIUM_FILES = {
    "config.json": (718, "ef1a44d889ad1a0acc7731c78134f1b87d2d222f110e97dd10fd4117331caf22"),
    "generation_config.json": (
        124,
        "b90eadacf585a743a30ea51e8b5c88b8d282a2a34dc0c7e556d0987cdbd68805",
    ),
    "merges.txt": (456_318, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
    "vocab.json": (1_042_301, "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"),
    "tokenizer.json": (
        1_355_256,
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    "tokenizer_config.json": (
        26,
        "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    ),
    "model.safetensors": (
        1_519_984_962,
        "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
    ),
}
"""Each file GReaT's load reads from GPT-2 medium at the pinned revision, with its size and
sha256 (ADR `research/language-model-comparators`)."""


def test_gpt2_medium_is_the_seven_files_its_load_reads_at_one_revision():
    assert {s.filename: (s.size, s.sha256) for s in GPT2_MEDIUM} == GPT2_MEDIUM_FILES
    matches = [URL.fullmatch(s.url) for s in GPT2_MEDIUM]
    assert all(matches)
    revisions = {m.group(1) for m in matches if m}
    assert revisions == {"6dcaa7a952f72f9298047fd5137cd6e4f05f41da"}
    assert all("/openai-community/gpt2-medium/" in s.url for s in GPT2_MEDIUM)
    assert all(s.agreement is None for s in GPT2_MEDIUM)
    assert set(GPT2_MEDIUM) <= set(WEIGHTS)
