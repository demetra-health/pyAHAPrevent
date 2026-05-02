"""Validation tests for add-on range rules 13-15 (spec 03 table).

These rules apply to the ``uacr``, ``hba1c`` and ``sdi`` parameters of the
add-on models. Present-but-out-of-range values trigger all-NaN output;
NaN values (absent measurement) are valid and use the missing-coefficient
path in the equations.
"""

from __future__ import annotations

import pandas as pd

from pyahaprevent import (
    prevent_full_single,
    prevent_hba1c_single,
    prevent_sdi_single,
    prevent_uacr_single,
)


def _assert_all_nan(result):
    for c in result:
        assert pd.isna(result[c]), f"{c} should be NaN (got {result[c]})"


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
        _assert_all_nan(r)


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
        _assert_all_nan(r)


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
        _assert_all_nan(r)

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
        _assert_all_nan(r)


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
        _assert_all_nan(r)
