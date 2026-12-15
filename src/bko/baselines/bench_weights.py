"""Every pinned weights file a comparator outside the lock loads, one `Source` per loaded file.

Each URL is a Hugging Face file at a 40-hex revision, so the bytes behind it cannot move, and each
sha256 is the file's: an LFS file's object id at that revision, a small file's computed from the
revision's bytes. The parent fetches and verifies a file (`present`, through
`bko.datasets.fetch.ensure`) before the tool receives its local path, and the tool loads that path
offline (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Final

from bko.datasets.fetch import UrlOpener, ensure
from bko.datasets.sources import Agreement, Source


logger = logging.getLogger(__name__)

REVISION: Final = re.compile(r"/resolve/([^/]+)/")
"""A Hugging Face file URL's revision."""


TABPFN_3_5: Final = Source(
    name="tabpfn-3-5",
    url=(
        "https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/"
        "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/tabpfn-v3.5-20260909.safetensors"
    ),
    filename="tabpfn-v3.5-20260909.safetensors",
    size=876_027_932,
    sha256="ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3",
    agreement=Agreement("TABPFN-3.5 License v1.0"),
)
"""TabPFN v3.5's binary classifier checkpoint, kept under its published file name, from which
`tabpfn` reads the model version. Its licence is non-commercial and personal to each user who
accepts it (ADR `research/modern-comparators`)."""

GPT2_MEDIUM_REVISION: Final = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
"""The revision of `openai-community/gpt2-medium` every GPT-2 medium file is pinned at."""


def _gpt2_medium(filename: str, size: int, sha256: str) -> Source:
    """One GPT-2 medium file at `GPT2_MEDIUM_REVISION`, in its own snapshot directory."""
    return Source(
        name=f"gpt2-medium-{filename.replace('.', '-').replace('_', '-')}",
        url=(
            "https://huggingface.co/openai-community/gpt2-medium/resolve/"
            f"{GPT2_MEDIUM_REVISION}/{filename}"
        ),
        filename=filename,
        size=size,
        sha256=sha256,
        agreement=None,
    )


GPT2_MEDIUM: Final[tuple[Source, ...]] = (
    _gpt2_medium(
        "config.json", 718, "ef1a44d889ad1a0acc7731c78134f1b87d2d222f110e97dd10fd4117331caf22"
    ),
    _gpt2_medium(
        "generation_config.json",
        124,
        "b90eadacf585a743a30ea51e8b5c88b8d282a2a34dc0c7e556d0987cdbd68805",
    ),
    _gpt2_medium(
        "merges.txt", 456_318, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
    ),
    _gpt2_medium(
        "vocab.json", 1_042_301, "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
    ),
    _gpt2_medium(
        "tokenizer.json",
        1_355_256,
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    _gpt2_medium(
        "tokenizer_config.json",
        26,
        "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    ),
    _gpt2_medium(
        "model.safetensors",
        1_519_984_962,
        "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
    ),
)
"""GPT-2 medium (355M parameters), GReaT's base model: the seven files its load reads, each under
its published name, which `bench/great/fit.py` links into one model directory. The model card
gives its licence as MIT (ADR `research/language-model-comparators`)."""

WEIGHTS: Final[tuple[Source, ...]] = (TABPFN_3_5, *GPT2_MEDIUM)
"""Every weights pin, in the order the comparators were added."""


def present(source: Source, root: Path, open_url: UrlOpener) -> tuple[Path, dict[str, object]]:
    """`source` made present under `root` and verified, with its fit record's `weights` entry.

    Each file logs one INFO line once it is present and verified, naming its sha256 and, for a
    file held under an agreement, its licence, so a run's log shows every weights file it loaded
    and the licence each carries.

    Raises:
        DatasetError, OSError: As `bko.datasets.fetch.ensure`.
    """
    path = ensure(source, root, open_url=open_url)
    logger.info(
        "weights source=%s file=%s sha256=%s licence=%r",
        source.name,
        source.filename,
        source.sha256,
        None if source.agreement is None else source.agreement.name,
    )
    revision = REVISION.search(source.url)
    entry: dict[str, object] = {
        "source": source.name,
        "revision": None if revision is None else revision.group(1),
        "file": source.filename,
        "sha256": source.sha256,
    }
    return path, entry
