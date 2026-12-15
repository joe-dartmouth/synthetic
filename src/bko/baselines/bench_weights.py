"""Every pinned weights file a comparator outside the lock loads, one `Source` per loaded file.

Each URL is a Hugging Face file at a 40-hex revision, so the bytes behind it cannot move, and each
sha256 is the file's LFS object id at that revision. The parent fetches and verifies a file
(`bko.datasets.fetch.ensure`) before the tool receives its local path, and the tool loads that path
offline (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

from typing import Final

from bko.datasets.sources import Agreement, Source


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
