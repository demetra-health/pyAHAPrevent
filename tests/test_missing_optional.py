"""Tests for the 'missing coefficient' path in add-on models.

When uacr / hba1c / sdi is NaN, the model substitutes a pre-fit 'missing'
constant for the usual addon contribution. This file verifies that path is
numerically distinct from the present-value path AND produces the expected
finite output (not NaN).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import (
    prevent_full_single,
    prevent_hba1c_single,
    prevent_sdi_single,
    prevent_uacr_single,
)

_VALID_BASE = dict(
    sex=0,
    age=50,
    tc=220,
    hdl=55,
    sbp=130,
    dm=0,
    smoking=1,
    bmi=30,
    egfr=85,
    bptreat=0,
    statin=1,
)


class TestUacrMissingPath:
    def test_nan_uacr_finite_output(self):
        r = prevent_uacr_single(**_VALID_BASE, uacr=np.nan)
        for v in r.values():
            assert not pd.isna(v)

    def test_nan_differs_from_present(self):
        # Providing uacr=30 vs NaN should yield different outputs (the missing
        # constant is not numerically equal to log(30)*coef for any patient).
        r_nan = prevent_uacr_single(**_VALID_BASE, uacr=np.nan)
        r_val = prevent_uacr_single(**_VALID_BASE, uacr=30.0)
        assert r_nan["prevent_uacr_10yr_CVD"] != r_val["prevent_uacr_10yr_CVD"]


class TestHba1cMissingPath:
    def test_nan_hba1c_finite_output(self):
        r = prevent_hba1c_single(**_VALID_BASE, hba1c=np.nan)
        for v in r.values():
            assert not pd.isna(v)

    def test_nan_differs_from_present(self):
        r_nan = prevent_hba1c_single(**_VALID_BASE, hba1c=np.nan)
        r_val = prevent_hba1c_single(**_VALID_BASE, hba1c=6.0)
        assert r_nan["prevent_hba1c_10yr_CVD"] != r_val["prevent_hba1c_10yr_CVD"]


class TestSdiMissingPath:
    def test_nan_sdi_finite_output(self):
        r = prevent_sdi_single(**_VALID_BASE, sdi=np.nan)
        for v in r.values():
            assert not pd.isna(v)

    def test_nan_differs_from_present(self):
        r_nan = prevent_sdi_single(**_VALID_BASE, sdi=np.nan)
        r_val = prevent_sdi_single(**_VALID_BASE, sdi=8)
        assert r_nan["prevent_sdi_10yr_CVD"] != r_val["prevent_sdi_10yr_CVD"]


class TestFullAllMissing:
    def test_all_optional_nan_finite(self):
        r = prevent_full_single(
            **_VALID_BASE,
            uacr=np.nan,
            hba1c=np.nan,
            sdi=np.nan,
        )
        for v in r.values():
            assert not pd.isna(v)
