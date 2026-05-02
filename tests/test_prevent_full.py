"""Numerical tests for the full model against R vignette ground truth.

The full-model vignette is a 4-row DataFrame that exercises all the key
behaviours together: valid full computation (row 0), age > 59 producing NaN
for 30-year outcomes (row 1), missing BMI producing NaN for HF (row 2), and
missing HDL/statin producing NaN for CVD/ASCVD (row 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import prevent_full_batch, prevent_full_single
from tests.vignette_utils import (
    assert_frames_close,
    assert_series_close,
    load_vignette,
)


class TestPreventFullVignetteBatch:
    def test_batch_matches_r(self):
        inputs_df, expected_df = load_vignette("full")
        actual_df = prevent_full_batch(inputs_df)
        assert_frames_close(actual_df, expected_df)


class TestPreventFullVignetteSingle:
    def test_every_row_single_matches_batch(self):
        inputs_df, expected_df = load_vignette("full")
        for i in range(len(inputs_df)):
            row_inputs = inputs_df.iloc[i].to_dict()
            result = prevent_full_single(**row_inputs)
            assert_series_close(pd.Series(result), expected_df.iloc[i])


class TestPreventFullAllOptionalsNaN:
    def test_all_optionals_nan(self):
        r = prevent_full_single(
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
            uacr=np.nan,
            hba1c=np.nan,
            sdi=np.nan,
        )
        for v in r.values():
            assert not pd.isna(v)
