"""Every pinned weights file a comparator outside the lock loads, one `Source` per loaded file.

Each URL is a Hugging Face file at a 40-hex revision, so the bytes behind it cannot move, and each
sha256 is the file's LFS object id at that revision. The parent fetches and verifies a file
(`present`, through `bko.datasets.fetch.ensure`) before the tool receives its local path, and the
tool loads that path offline (ADR `tooling/out-of-lock-comparator-arms`).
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

WEIGHTS: Final[tuple[Source, ...]] = (TABPFN_3_5,)
"""Every weights pin, in the order the comparators were added."""


def present(source: Source, root: Path, open_url: UrlOpener) -> tuple[Path, dict[str, object]]:
    """`source` made present under `root` and verified, with its fit record's `weights` entry.

    A file held under an agreement logs one INFO line naming it each time it is made present, so
    a run's log shows the licence its weights carry.

    Raises:
        DatasetError, OSError: As `bko.datasets.fetch.ensure`.
    """
    if source.agreement is not None:
        logger.info(
            "weights source=%s file=%s licence=%r",
            source.name,
            source.filename,
            source.agreement.name,
        )
    path = ensure(source, root, open_url=open_url)
    revision = REVISION.search(source.url)
    entry: dict[str, object] = {
        "source": source.name,
        "revision": None if revision is None else revision.group(1),
        "file": source.filename,
        "sha256": source.sha256,
    }
    return path, entry
