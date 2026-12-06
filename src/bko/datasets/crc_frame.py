"""The CRC frames: each excerpt's codebook, built from the literals its text records hold.

`age` is `AGEP` as an integer, numeric over the records' range, and `sex` is `SEX`, 1 for `1` and 0
for `2`. `DERIVED`'s fields are no feature. Every other field is coded by its literals, each code
meaning its literal: an integer-text field keeps each integer as its code, `PINCP` is coded by rank
in numeric order from 0 and `PUMA` by rank in lexicographic order from 0, and `N` takes the code
one above the field's greatest. The label is 1 where `PINCP` is not `N` and exceeds `THRESHOLD`.
Descriptions follow SDNist's data dictionary (`sdnist-2025`). ADR `research/crc-acs-comparison`
records the frames.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Final

import pandas as pd

from bko.datasets.cells import LABEL, LABEL_CODES, SEXES
from bko.datasets.crc import CRC_FIELDS, DERIVED, MISSING, SEX_CODES, THRESHOLD
from bko.datasets.errors import ContractError
from bko.datasets.frames import FrameSpec, RangeConstraint


FEATURES: Final = tuple(
    {"AGEP": "age", "SEX": "sex"}.get(name, name) for name in CRC_FIELDS if name not in DERIVED
)
"""The frame's features in header order: `AGEP` as `age`, `SEX` as `sex`, `DERIVED`'s left out."""

PLACES: Final[Mapping[str, str]] = {
    "crc-ma": "Massachusetts",
    "crc-tx": "Texas",
    "crc-national": "national",
}
"""Each CRC dataset's excerpt, as its cohort names it."""

_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "age": "person's age (AGEP)",
    "sex": "person's gender (SEX)",
    "PUMA": "public use microdata area code",
    "MSP": "marital status",
    "HISP": "Hispanic origin",
    "RAC1P": "person's race",
    "NOC": "number of own children in household (unweighted)",
    "NPF": "number of persons in family (unweighted)",
    "HOUSING_TYPE": "housing unit or group quarters",
    "OWN_RENT": "housing unit rented or owned",
    "INDP": "industry codes",
    "EDU": "educational attainment",
    "PINCP": "person's total income in dollars",
    "PINCP_DECILE": (
        "person's total income rank (with respect to their state) discretized into 10% bins"
    ),
    "POVPIP": "income-to-poverty ratio (ex: 250 = 2.5 x poverty line)",
    "DVET": "veteran service connected disability rating (percentage)",
    "DREM": "cognitive difficulty",
    "DPHY": "ambulatory (walking) difficulty",
    "DEYE": "vision difficulty",
    "DEAR": "hearing difficulty",
    "PWGTP": "person's sampling weight",
    "WGTP": "housing unit sampling weight",
    LABEL: f"person's total income above ${THRESHOLD:,}",
}


def _income(literal: str) -> float:
    """`PINCP`'s `literal` as a number.

    Raises:
        ContractError: If it is no finite decimal number.
    """
    try:
        value = float(literal)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        msg = f"PINCP holds {literal!r}, not a number"
        raise ContractError(msg)
    return value


_RANKED: Final[Mapping[str, Callable[[str], tuple[float, str]]]] = {
    "PINCP": lambda literal: (_income(literal), literal),
    "PUMA": lambda literal: (0.0, literal),
}
"""The fields coded by rank, each with its sort key: `PINCP` numeric, `PUMA` lexicographic."""


def _codes(name: str, literals: pd.Series) -> dict[int, str]:
    """`name`'s codebook over `literals`, `N` one above the greatest code.

    Raises:
        ContractError: If an integer-text field holds a literal that is not canonical integer text.
    """
    held = sorted(set(literals.tolist()) - {MISSING})
    if name in _RANKED:
        book = dict(enumerate(sorted(held, key=_RANKED[name])))
    else:
        bad = [literal for literal in held if not _canonical(literal)]
        if bad:
            msg = f"{name} holds {bad[0]!r}, not integer text"
            raise ContractError(msg)
        book = {int(literal): literal for literal in held}
    if MISSING in set(literals):
        book[max(book, default=-1) + 1] = MISSING
    return dict(sorted(book.items()))


def _canonical(literal: str) -> bool:
    """Whether `literal` is an integer written as `str(int(literal))` writes it."""
    try:
        return str(int(literal)) == literal
    except ValueError:
        return False


def crc_frame(records: pd.DataFrame, *, name: str) -> FrameSpec:
    """The frame of `records`, an excerpt's text records (`bko.datasets.crc.excerpt_records`).

    Raises:
        ContractError: If `AGEP` is not canonical integer text, `SEX` holds other than `1` and `2`,
            an integer-text field holds a literal that is not canonical integer text, or `PINCP`
            one that is neither `N` nor a finite number.
    """
    ages = records["AGEP"]
    if not ages.map(_canonical).all():
        msg = f"{name}: AGEP holds a value that is not integer text"
        raise ContractError(msg)
    sexes = set(records["SEX"].tolist()) - set(SEX_CODES)
    if sexes:
        msg = f"{name}: SEX holds {sorted(sexes)}, not 1 or 2"
        raise ContractError(msg)
    categorical = tuple(field for field in FEATURES if field != "age")
    codebook = {
        field: SEXES if field == "sex" else _codes(field, records[field]) for field in categorical
    }
    numbers = ages.astype("int64")
    return FrameSpec(
        name=name,
        features=FEATURES,
        numeric=("age",),
        fractional=(),
        fraction_digits=0,
        categorical=categorical,
        codebook=codebook,
        descriptions=_DESCRIPTIONS,
        ranges=(
            RangeConstraint(
                field="age",
                unit="a",
                low=int(numbers.min()),
                high=int(numbers.max()),
                source="sdnist-2025",
                limits=(
                    "the least and greatest value over the loaded records; a value outside them "
                    "is unseen, not impossible"
                ),
            ),
        ),
        label_codes=tuple(sorted(LABEL_CODES)),
        label_meanings={
            0: f"person's total income at most ${THRESHOLD:,}, or not applicable",
            1: f"person's total income above ${THRESHOLD:,}",
        },
        edges=(18, 45, 65),
        study="income above $50,000 among a state's or the nation's residents",
        cohort=(
            f"person in the {PLACES[name]} ACS 2019 data excerpt of the NIST Collaborative "
            "Research Cycle"
        ),
    )


def coded_records(records: pd.DataFrame, frame: FrameSpec) -> pd.DataFrame:
    """Code `records`, an excerpt's text records, under `frame`, the frame built from them.

    Returns:
        `frame.columns`, all int64, indexed as `records` are.

    Raises:
        KeyError: If a literal is not in its field's codebook.
        ContractError: If `PINCP` holds a literal that is neither `N` nor a finite number.
    """
    columns: dict[str, pd.Series] = {
        "age": records["AGEP"].astype("int64"),
        "sex": records["SEX"].map(SEX_CODES),
    }
    for field in frame.categorical:
        if field != "sex":
            codes = {literal: code for code, literal in frame.codebook[field].items()}
            columns[field] = records[field].map(lambda literal, codes=codes: codes[literal])
    columns[LABEL] = records["PINCP"].map(
        lambda literal: literal != MISSING and _income(literal) > THRESHOLD
    )
    coded = pd.DataFrame({name: columns[name] for name in frame.columns}).astype("int64")
    coded.index = records.index
    return coded
