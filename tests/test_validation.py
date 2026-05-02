"""Validation tests: one per rule from spec 03 §Complete Validation Rules.

Each test uses otherwise-valid inputs and mutates one field to an invalid
value, then verifies the correct set of output cells is NaN while the others
remain finite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import (
    prevent_base_single,
    prevent_full_single,
    prevent_hba1c_single,
    prevent_sdi_single,
    prevent_uacr_single,
)

_VALID_BASE = dict(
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

_ALL_BASE_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_10yr_HF",
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
    "prevent_base_30yr_HF",
)
_CVD_ASCVD_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
)
_HF_COLS = ("prevent_base_10yr_HF", "prevent_base_30yr_HF")
_30YR_COLS = (
    "prevent_base_30yr_CVD",
    "prevent_base_30yr_ASCVD",
    "prevent_base_30yr_HF",
)
_10YR_COLS = (
    "prevent_base_10yr_CVD",
    "prevent_base_10yr_ASCVD",
    "prevent_base_10yr_HF",
)


def _run(**overrides):
    kwargs = {**_VALID_BASE, **overrides}
    return prevent_base_single(**kwargs)


def _assert_nan_cols(result, nan_cols, finite_cols=()):
    for c in nan_cols:
        assert pd.isna(result[c]), f"{c} should be NaN"
    for c in finite_cols:
        assert not pd.isna(result[c]), f"{c} should be finite"


class TestSex:
    def test_sex_nan_all_nan(self):
        _assert_nan_cols(_run(sex=np.nan), _ALL_BASE_COLS)

    def test_sex_invalid_value_all_nan(self):
        _assert_nan_cols(_run(sex=2), _ALL_BASE_COLS)


class TestAge:
    def test_age_nan_all_nan(self):
        _assert_nan_cols(_run(age=np.nan), _ALL_BASE_COLS)

    def test_age_below_30_all_nan(self):
        _assert_nan_cols(_run(age=25), _ALL_BASE_COLS)

    def test_age_above_79_all_nan(self):
        _assert_nan_cols(_run(age=85), _ALL_BASE_COLS)

    def test_age_band_60_79_only_30yr_nan(self):
        r = _run(age=70)
        _assert_nan_cols(r, _30YR_COLS, finite_cols=_10YR_COLS)

    def test_age_exactly_60_30yr_nan(self):
        # R: age>59 triggers 30yr NaN. So age=60 should mask 30yr.
        r = _run(age=60)
        _assert_nan_cols(r, _30YR_COLS, finite_cols=_10YR_COLS)

    def test_age_exactly_59_all_finite(self):
        r = _run(age=59)
        for c in _ALL_BASE_COLS:
            assert not pd.isna(r[c])


class TestTc:
    def test_tc_nan_cvd_ascvd_nan(self):
        _assert_nan_cols(_run(tc=np.nan), _CVD_ASCVD_COLS, finite_cols=_HF_COLS)

    def test_tc_below_range_cvd_ascvd_nan(self):
        _assert_nan_cols(_run(tc=100), _CVD_ASCVD_COLS, finite_cols=_HF_COLS)

    def test_tc_above_range_cvd_ascvd_nan(self):
        _assert_nan_cols(_run(tc=400), _CVD_ASCVD_COLS, finite_cols=_HF_COLS)


class TestHdl:
    def test_hdl_nan_cvd_ascvd_nan(self):
        _assert_nan_cols(_run(hdl=np.nan), _CVD_ASCVD_COLS, finite_cols=_HF_COLS)

    def test_hdl_out_of_range_cvd_ascvd_nan(self):
        _assert_nan_cols(_run(hdl=150), _CVD_ASCVD_COLS, finite_cols=_HF_COLS)


class TestSbp:
    def test_sbp_out_of_range_all_nan(self):
        _assert_nan_cols(_run(sbp=80), _ALL_BASE_COLS)
        _assert_nan_cols(_run(sbp=220), _ALL_BASE_COLS)


class TestDm:
    def test_dm_invalid_all_nan(self):
        _assert_nan_cols(_run(dm=2), _ALL_BASE_COLS)
        _assert_nan_cols(_run(dm=np.nan), _ALL_BASE_COLS)


class TestSmoking:
    def test_smoking_invalid_all_nan(self):
        _assert_nan_cols(_run(smoking=2), _ALL_BASE_COLS)


class TestEgfr:
    def test_egfr_nonpositive_all_nan(self):
        _assert_nan_cols(_run(egfr=0), _ALL_BASE_COLS)
        _assert_nan_cols(_run(egfr=-5), _ALL_BASE_COLS)


class TestBptreat:
    def test_bptreat_invalid_all_nan(self):
        _assert_nan_cols(_run(bptreat=2), _ALL_BASE_COLS)


class TestStatin:
    def test_statin_invalid_cvd_ascvd_nan_only(self):
        r = _run(statin=2)
        _assert_nan_cols(r, _CVD_ASCVD_COLS, finite_cols=_HF_COLS)


class TestBmi:
    def test_bmi_below_range_hf_nan(self):
        r = _run(bmi=15)
        _assert_nan_cols(r, _HF_COLS, finite_cols=_CVD_ASCVD_COLS)

    def test_bmi_at_40_hf_nan(self):
        # bmi >= 40 is invalid, so bmi=40 exactly must mask HF.
        r = _run(bmi=40.0)
        _assert_nan_cols(r, _HF_COLS, finite_cols=_CVD_ASCVD_COLS)

    def test_bmi_just_under_40_hf_finite(self):
        r = _run(bmi=39.9)
        for c in _ALL_BASE_COLS:
            assert not pd.isna(r[c])


class TestUacrRange:
    def test_negative_uacr_all_nan(self):
        r = prevent_uacr_single(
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
            uacr=-1.0,
        )
        for c in r:
            assert pd.isna(r[c])


class TestHba1cRange:
    def test_nonpositive_hba1c_all_nan(self):
        r = prevent_hba1c_single(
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
            hba1c=0.0,
        )
        for c in r:
            assert pd.isna(r[c])


class TestSdiRange:
    def test_sdi_out_of_range_all_nan(self):
        r = prevent_sdi_single(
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
            sdi=11,
        )
        for c in r:
            assert pd.isna(r[c])

    def test_sdi_fractional_all_nan(self):
        r = prevent_sdi_single(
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
            sdi=5.5,
        )
        for c in r:
            assert pd.isna(r[c])


class TestFullModelAddonRanges:
    def test_negative_uacr_in_full_all_nan(self):
        r = prevent_full_single(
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
            uacr=-1.0,
            hba1c=5.5,
            sdi=5,
        )
        for c in r:
            assert pd.isna(r[c])
