"""`bko-direct-2` over Synthea's field rows and the pinned releases in `data/`.

It never fetches and never calls the API; run it with `--releases` once
`python -m bko.ontology check` has fetched the releases (docs/DEVELOPMENT.md, Ontologies).
"""

from __future__ import annotations

from typing import NoReturn

import pytest

from bko.datasets.fetch import default_data_dir
from bko.evaluate.direct_arms import DIRECT_2_ARM
from bko.evaluate.experiment import DIRECT_ARMS
from bko.gaps.scope import load_scope
from bko.generate.direct import plan_hierarchy
from bko.ontology.frames import SYNTHEA_FIELD_ROWS, SYNTHEA_FRAME
from bko.ontology.mapping import RELEASES


pytestmark = [pytest.mark.releases, pytest.mark.integration]


def _no_fetch(url: str, timeout: float) -> NoReturn:
    pytest.fail(f"a release is absent from the data root, and this test never fetches: {url}")


def test_e23_synthea_rows_build_an_is_a_pair():
    """`e23-synthea`'s `bko-direct-2` reads a hierarchy, so `run_direct` does not refuse it."""
    concepts = {row.concept for row in SYNTHEA_FIELD_ROWS}
    ontologies, _ = load_scope(concepts, default_data_dir(), releases=RELEASES, open_url=_no_fetch)
    spec = DIRECT_ARMS[DIRECT_2_ARM]
    hierarchy = plan_hierarchy(SYNTHEA_FIELD_ROWS, ontologies, SYNTHEA_FRAME, spec)
    assert hierarchy is not None
    assert hierarchy.pairs == (("MONDO:0041656", "MONDO:0005068"),)
