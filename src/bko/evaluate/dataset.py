"""The datasets a named run can score: the leaf `bko.evaluate.data` and `data_reach` both import.

`CataloguedDataset` names the members a catalog entry backs (`bko.ontology.catalog`), and
`is_catalogued` narrows a member to them, so every reader that dispatches on a dataset names them
once.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal, TypeIs, get_args

from bko.datasets.acs import ACS_NAME
from bko.datasets.nhamcs import NHAMCS_NAME
from bko.datasets.nhanes import NHANES_NAME
from bko.datasets.nvd import NVD_NAME
from bko.datasets.physionet2012 import PHYSIONET2012_NAME
from bko.datasets.support2 import SUPPORT2_NAME
from bko.datasets.vcdb import VCDB_NAME
from bko.ontology.code_frames import DIABETES_CODES_NAME
from bko.ontology.frames import DIABETES_GROUPS_NAME, DIABETES_NAME


class Dataset(StrEnum):
    """The datasets a named run can score."""

    UCI = "uci"
    SYNTHEA = "synthea"
    DIABETES = DIABETES_NAME
    DIABETES_CODES = DIABETES_CODES_NAME
    DIABETES_GROUPS = DIABETES_GROUPS_NAME
    TABLESHIFT_ID = "tableshift-id"
    TABLESHIFT_OOD = "tableshift-ood"
    SUPPORT2 = SUPPORT2_NAME
    ACS = ACS_NAME
    NHANES = NHANES_NAME
    NHAMCS = NHAMCS_NAME
    PHYSIONET2012 = PHYSIONET2012_NAME
    DIABETES_SUPPORTED = "diabetes-supported"
    DIABETES_AUTO_LEXICAL = "diabetes-auto-lexical"
    DIABETES_AUTO_LOCAL = "diabetes-auto-local"
    DIABETES_PERMUTED = "diabetes-permuted"
    DIABETES_CODES_AUTO_LEXICAL = "diabetes-codes-auto-lexical"
    DIABETES_CODES_AUTO_LOCAL = "diabetes-codes-auto-local"
    DIABETES_CODES_PERMUTED = "diabetes-codes-permuted"
    CRC_MA = "crc-ma"
    CRC_TX = "crc-tx"
    CRC_NATIONAL = "crc-national"
    NVD = NVD_NAME
    VCDB = VCDB_NAME


type CataloguedDataset = Literal[
    Dataset.SUPPORT2,
    Dataset.ACS,
    Dataset.NHANES,
    Dataset.NHAMCS,
    Dataset.PHYSIONET2012,
    Dataset.CRC_MA,
    Dataset.CRC_TX,
    Dataset.CRC_NATIONAL,
    Dataset.NVD,
    Dataset.VCDB,
]
"""The members a catalog entry backs, whose data and rows the context's catalog holds."""

CATALOGUED: Final[frozenset[Dataset]] = frozenset(get_args(CataloguedDataset.__value__))
"""`CataloguedDataset`'s members, for the guard to test at run time."""


def is_catalogued(dataset: Dataset) -> TypeIs[CataloguedDataset]:
    """Whether `dataset` is one a catalog entry backs, narrowing it for the type checker."""
    return dataset in CATALOGUED
