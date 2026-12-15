"""Every method by name, and `augment`, the one call the command and the harness make."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

import pandas as pd

from bko.baselines.bayes_net import bayes_net
from bko.baselines.bench import BENCH, bench_method
from bko.baselines.bootstrap import label_bootstrap
from bko.baselines.classical import cart, gaussian_copula
from bko.baselines.controls import class_weighting, no_augmentation
from bko.baselines.cuts_constraints import DIABETES_PAIRS, constraints
from bko.baselines.diffusion import tabddpm
from bko.baselines.errors import BaselineError
from bko.baselines.multilevel import hb_marginals
from bko.baselines.oversample import adasyn, smote
from bko.baselines.pooling import eb_marginals, marginals, row_resample
from bko.baselines.records import Baseline, check
from bko.baselines.request import Method, Request
from bko.baselines.synthesizers import ctgan, tvae
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME


CUTS_SPEC: Final = replace(
    BENCH[Method.CUTS],
    parameters=(
        *BENCH[Method.CUTS].parameters,
        *constraints(DIABETES_FIELD_ROWS, DIABETES_PAIRS, DIABETES_FRAME),
    ),
)
"""CuTS's spec with K's constraints on the Diabetes frame, the frame its arm runs on
(`bko.baselines.cuts_constraints`); `bench/cuts/fit.py` refuses another frame."""

type Runner = Callable[[pd.DataFrame, Request], Baseline]
"""Builds one method's `Baseline` from a training split and a request."""

METHODS: Final[Mapping[Method, Runner]] = MappingProxyType(
    {
        Method.NONE: no_augmentation,
        Method.CLASS_WEIGHT: class_weighting,
        Method.SMOTE: smote,
        Method.ADASYN: adasyn,
        Method.CTGAN: ctgan,
        Method.TVAE: tvae,
        Method.GAUSSIAN_COPULA: gaussian_copula,
        Method.CART: cart,
        Method.BAYES_NET: bayes_net,
        Method.TABDDPM: tabddpm,
        Method.LABEL_BOOTSTRAP: label_bootstrap,
        Method.ROW_RESAMPLE: row_resample,
        Method.MARGINALS: marginals,
        Method.EB_MARGINALS: eb_marginals,
        Method.HB_MARGINALS: hb_marginals,
        Method.ARF: bench_method(BENCH[Method.ARF]),
        Method.FOREST_DIFFUSION: bench_method(BENCH[Method.FOREST_DIFFUSION]),
        Method.TABSYN: bench_method(BENCH[Method.TABSYN]),
        Method.CUTS: bench_method(CUTS_SPEC),
        Method.GREAT: bench_method(BENCH[Method.GREAT]),
        Method.REALTABFORMER: bench_method(BENCH[Method.REALTABFORMER]),
    }
)
"""Each built method's runner; the command offers exactly these."""


def augment(
    train: pd.DataFrame,
    method: Method,
    request: Request,
    *,
    methods: Mapping[Method, Runner] = METHODS,
) -> Baseline:
    """Run `method` on the training split `train` and check its output against the contract.

    Raises:
        BaselineError: If a control is asked for rows, a row-adding method for none, or the method
            cannot fill the request.
        OutputContractError: If the method's output breaks the contract.
    """
    if method.adds_rows != (request.rows > 0):
        need = "at least one row" if method.adds_rows else "no rows"
        msg = f"{method} needs {need}; the request adds {request.rows}"
        raise BaselineError(msg)
    baseline = methods[method](train, request)
    check(baseline, train, request)
    return baseline
