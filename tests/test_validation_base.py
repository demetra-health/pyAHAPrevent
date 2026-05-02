"""Validation tests for base rules 1-12 (spec 03 table).

Each test uses otherwise-valid inputs and mutates one field to an invalid
value, then verifies the correct set of output cells is NaN while the
others remain finite. Add-on model range rules (13-15) live in
``test_validation_addons.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests._validation_helpers import (
    ALL_BASE_COLS,
    CVD_ASCVD_COLS,
    HF_COLS,
    TEN_YR_COLS,
    THIRTY_YR_COLS,
    assert_nan_cols,
    run_base,
)


class TestSex:
    def test_sex_nan_all_nan(self):
        assert_nan_cols(run_base(sex=np.nan), ALL_BASE_COLS)

    def test_sex_invalid_value_all_nan(self):
        assert_nan_cols(run_base(sex=2), ALL_BASE_COLS)


class TestAge:
    def test_age_nan_all_nan(self):
        assert_nan_cols(run_base(age=np.nan), ALL_BASE_COLS)

    def test_age_below_30_all_nan(self):
        assert_nan_cols(run_base(age=25), ALL_BASE_COLS)

    def test_age_above_79_all_nan(self):
        assert_nan_cols(run_base(age=85), ALL_BASE_COLS)

    def test_age_band_60_79_only_30yr_nan(self):
        r = run_base(age=70)
        assert_nan_cols(r, THIRTY_YR_COLS, finite_cols=TEN_YR_COLS)

    def test_age_exactly_60_30yr_nan(self):
        # R: age>59 triggers 30yr NaN.
        r = run_base(age=60)
        assert_nan_cols(r, THIRTY_YR_COLS, finite_cols=TEN_YR_COLS)

    def test_age_exactly_59_all_finite(self):
        r = run_base(age=59)
        for c in ALL_BASE_COLS:
            assert not pd.isna(r[c])


class TestTc:
    def test_tc_nan_cvd_ascvd_nan(self):
        assert_nan_cols(run_base(tc=np.nan), CVD_ASCVD_COLS, finite_cols=HF_COLS)

    def test_tc_below_range_cvd_ascvd_nan(self):
        assert_nan_cols(run_base(tc=100), CVD_ASCVD_COLS, finite_cols=HF_COLS)

    def test_tc_above_range_cvd_ascvd_nan(self):
        assert_nan_cols(run_base(tc=400), CVD_ASCVD_COLS, finite_cols=HF_COLS)


class TestHdl:
    def test_hdl_nan_cvd_ascvd_nan(self):
        assert_nan_cols(run_base(hdl=np.nan), CVD_ASCVD_COLS, finite_cols=HF_COLS)

    def test_hdl_out_of_range_cvd_ascvd_nan(self):
        assert_nan_cols(run_base(hdl=150), CVD_ASCVD_COLS, finite_cols=HF_COLS)


class TestSbp:
    def test_sbp_out_of_range_all_nan(self):
        assert_nan_cols(run_base(sbp=80), ALL_BASE_COLS)
        assert_nan_cols(run_base(sbp=220), ALL_BASE_COLS)


class TestDm:
    def test_dm_invalid_all_nan(self):
        assert_nan_cols(run_base(dm=2), ALL_BASE_COLS)
        assert_nan_cols(run_base(dm=np.nan), ALL_BASE_COLS)


class TestSmoking:
    def test_smoking_invalid_all_nan(self):
        assert_nan_cols(run_base(smoking=2), ALL_BASE_COLS)


class TestEgfr:
    def test_egfr_nonpositive_all_nan(self):
        assert_nan_cols(run_base(egfr=0), ALL_BASE_COLS)
        assert_nan_cols(run_base(egfr=-5), ALL_BASE_COLS)


class TestBptreat:
    def test_bptreat_invalid_all_nan(self):
        assert_nan_cols(run_base(bptreat=2), ALL_BASE_COLS)


class TestStatin:
    def test_statin_invalid_cvd_ascvd_nan_only(self):
        r = run_base(statin=2)
        assert_nan_cols(r, CVD_ASCVD_COLS, finite_cols=HF_COLS)


class TestBmi:
    def test_bmi_below_range_hf_nan(self):
        r = run_base(bmi=15)
        assert_nan_cols(r, HF_COLS, finite_cols=CVD_ASCVD_COLS)

    def test_bmi_at_40_hf_nan(self):
        # bmi >= 40 is invalid, so bmi=40 exactly must mask HF.
        r = run_base(bmi=40.0)
        assert_nan_cols(r, HF_COLS, finite_cols=CVD_ASCVD_COLS)

    def test_bmi_just_under_40_hf_finite(self):
        r = run_base(bmi=39.9)
        for c in ALL_BASE_COLS:
            assert not pd.isna(r[c])
