"""Every pinned download is shaped so `bko.datasets.fetch` can trust it."""

from __future__ import annotations

import re

import pytest

from bko.datasets import sources, sources_security
from bko.datasets.sources import (
    DO,
    HPO,
    HPO_OWL,
    MONDO,
    MONDO_OWL,
    NHAMCS_ED_2022,
    NHANES,
    OCCO,
    ROBOT_JAR,
    Agreement,
    Source,
    permits_sending,
)
from bko.datasets.sources_security import CWE_5_0, NVD, VCDB, VCDB_COMMIT, VERIS_VCDB


PINS = tuple(
    value
    for module in (sources, sources_security)
    for value in vars(module).values()
    if isinstance(value, Source)
)


def test_the_scan_finds_every_pin() -> None:
    assert {pin.name for pin in PINS} >= {
        "uci-heart-disease",
        "uci-diabetes-130",
        "synthea-jar",
        "mondo",
        "hpo",
        "do",
        "mondo-owl",
        "hpo-owl",
        "robot-jar",
        "support2",
        "occo",
        "acs-ma-2024",
        *(f"nhanes-{name}" for name in ("demo-l", "mcq-l", "bpxo-l", "bmx-l", "tchol-l")),
        "nhanes-hdl-l",
        "nhanes-ghb-l",
        "nhamcs-ed-2022",
        *(f"physionet2012-{name}" for name in ("set-a", "set-b", "set-c")),
        *(f"physionet2012-outcomes-{name}" for name in ("a", "b", "c")),
        *(f"nvd-{year}" for year in range(2016, 2024)),
        "cwe",
        "vcdb",
        "veris-vcdb",
    }


@pytest.mark.parametrize("pin", PINS, ids=lambda pin: pin.name)
def test_pin_shape(pin: Source) -> None:
    assert pin.url.startswith("https://")
    assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
    assert pin.size > 0
    assert "/" not in pin.filename
    assert ".." not in pin.filename


def test_pins_are_distinct() -> None:
    assert len({pin.name for pin in PINS}) == len(PINS)
    assert len({pin.sha256[:16] for pin in PINS}) == len(PINS)


@pytest.mark.parametrize(
    "pin", [MONDO, HPO, MONDO_OWL, HPO_OWL, ROBOT_JAR], ids=lambda pin: pin.name
)
def test_ontology_pins_name_a_tagged_release(pin: Source) -> None:
    assert "/releases/download/v" in pin.url
    assert "/latest/" not in pin.url


def test_the_do_pin_names_a_tag() -> None:
    assert re.search(r"/v\d{4}-\d{2}-\d{2}/", DO.url)
    assert "/main/" not in DO.url
    assert "/master/" not in DO.url


def test_the_occo_pin_names_a_tag() -> None:
    assert re.search(r"/v\d{4}-\d{2}-\d{2}/occo\.owl$", OCCO.url)
    assert "/main/" not in OCCO.url
    assert "/master/" not in OCCO.url
    assert OCCO.filename.endswith(".owl")


@pytest.mark.parametrize(
    ("pin", "url", "size", "sha256"),
    [
        (
            MONDO_OWL,
            "https://github.com/monarch-initiative/mondo/releases/download/v2026-10-06/mondo.owl",
            254_759_953,
            "cbf3e02cc0aefed4fa6925162a5b1d1a48fbf0418586341967d5fd68fd7185d1",
        ),
        (
            HPO_OWL,
            (
                "https://github.com/obophenotype/human-phenotype-ontology/releases/download/"
                "v2026-09-01/hp.owl"
            ),
            76_854_086,
            "8da35ec3b4cb494369b249acb9c2b3874a5a5839a91d5fae74b0d215b355138b",
        ),
        (
            ROBOT_JAR,
            "https://github.com/ontodev/robot/releases/download/v1.9.11/robot.jar",
            82_708_624,
            "53cd275c8e4c0dad1fc2c1c34174876795cd7d6b6926e1444adcbb0cb3c7ab26",
        ),
    ],
    ids=lambda value: value.name if isinstance(value, Source) else None,
)
def test_the_elk_pins_are_githubs_release_asset_metadata(
    pin: Source, url: str, size: int, sha256: str
) -> None:
    assert (pin.url, pin.size, pin.sha256, pin.agreement) == (url, size, sha256, None)
    assert pin.filename == url.rpartition("/")[2]


def test_each_owl_pin_is_its_obo_pins_release() -> None:
    assert MONDO_OWL.url.rpartition("/")[0] == MONDO.url.rpartition("/")[0]
    assert HPO_OWL.url.rpartition("/")[0] == HPO.url.rpartition("/")[0]


def test_each_nhanes_pin_is_its_component_file_at_nchs() -> None:
    base = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
    assert [(pin.url, pin.filename) for pin in NHANES] == [
        (f"{base}{name}.xpt", f"{name}.xpt")
        for name in ("DEMO_L", "MCQ_L", "BPXO_L", "BMX_L", "TCHOL_L", "HDL_L", "GHB_L")
    ]
    assert [pin.size for pin in NHANES] == [
        2_582_160,
        3_294_000,
        696_720,
        1_563_200,
        259_520,
        259_520,
        174_000,
    ]
    assert {pin.agreement for pin in NHANES} == {None}


def test_the_nhamcs_pin_is_the_ed_file_at_nchs() -> None:
    assert NHAMCS_ED_2022.url == (
        "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/ed2022.zip"
    )
    assert (NHAMCS_ED_2022.filename, NHAMCS_ED_2022.size) == ("ed2022.zip", 1_666_841)
    assert NHAMCS_ED_2022.agreement is None


def test_the_nvd_pins_name_the_projects_dated_release() -> None:
    for pin in NVD:
        assert re.fullmatch(
            r"https://github\.com/[\w.-]+/[\w.-]+/releases/download/data-nvd-\d{4}-\d{2}-\d{2}/"
            r"nvdcve-2\.0-\d{4}\.json\.gz",
            pin.url,
        )
        assert pin.url.endswith(f"/{pin.filename}")


def test_the_cwe_pin_names_a_versioned_catalog() -> None:
    assert re.fullmatch(r"https://cwe\.mitre\.org/data/xml/cwec_v\d+\.\d+\.xml\.zip", CWE_5_0.url)


def test_the_vcdb_pins_name_one_commit_of_vcdbs_repository() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", VCDB_COMMIT)
    assert VCDB.url == f"https://codeload.github.com/vz-risk/VCDB/tar.gz/{VCDB_COMMIT}"
    assert VERIS_VCDB.url == (
        f"https://raw.githubusercontent.com/vz-risk/VCDB/{VCDB_COMMIT}/vcdb-labels.json"
    )
    assert (VCDB.agreement, VERIS_VCDB.agreement) == (None, None)


@pytest.mark.parametrize(
    "sending",
    [
        "TBD",
        "tbd",
        " TBD ",
        "",
        "   ",
        "ok",
        "None",
        "clause TBD",
        "clause ",
        "clause 0",
        "clause 4.2 TBD",
        "TBD clause 4.2",
        " clause 4.2",
        "\u017fection 4.2",
    ],
)
def test_a_sending_that_names_no_clause_is_refused(sending):
    with pytest.raises(ValueError, match="clause"):
        Agreement("toy DUA", sending=sending)


@pytest.mark.parametrize("sending", ["clause 4.2", "Section 7", "article 3.1(b)"])
def test_a_sending_that_names_a_clause_permits_sending(sending):
    assert permits_sending(Agreement("toy DUA", sending=sending))


def test_an_agreement_without_sending_permits_none():
    assert not permits_sending(Agreement("toy DUA"))
