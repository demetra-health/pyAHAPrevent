"""Shared fixtures for validation tests.

Provides a valid-input template and column-set constants used by both
``test_validation_base.py`` and ``test_validation_addons.py``. Prefixes
are ``prevent_base_`` because these helpers default to calling
``prevent_base_single`` -- add-on tests supply their own prefix.
"""

from __future__ import annotations

import pandas as pd

from pyahaprevent import prevent_base_single

VALID_BASE = dict(
    sex=1,
    age=45,
    tc=200,
    hdl=60,
    sbp=120,
    dm=0,
    smoking=0,
    bmi=25,
    egfr=95,
    bptreat=0,
    statin=0,
)

ALL_BASE_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_10yr_HF",
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
    "prevent_base_30yr_HF",
)
CVD_ASCVD_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
)
HF_COLS = ("prevent_base_10yr_HF", "prevent_base_30yr_HF")
TEN_YR_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_10yr_HF",
)
THIRTY_YR_COLS = (
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
    "prevent_base_30yr_HF",
)


def run_base(**overrides):
    kwargs = {**VALID_BASE, **overrides}
    return prevent_base_single(**kwargs)


def assert_nan_cols(result, nan_cols, finite_cols=()):
    for c in nan_cols:
        assert pd.isna(result[c]), f"{c} should be NaN"
    for c in finite_cols:
        assert not pd.isna(result[c]), f"{c} should be finite"
