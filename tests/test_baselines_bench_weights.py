"""Every weights pin a comparator outside the lock loads (`bko.baselines.bench_weights`)."""

from __future__ import annotations

import re

import pytest

from bko.baselines.bench_weights import TABPFN_3_5, WEIGHTS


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
