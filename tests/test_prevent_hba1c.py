"""Numerical tests for the base + HbA1c model against R vignette ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import prevent_hba1c_batch, prevent_hba1c_single
from tests.vignette_utils import (
    assert_frames_close,
    assert_series_close,
    load_vignette,
)


class TestPreventHba1cVignette:
    def test_single_matches_r(self):
        inputs_df, expected_df = load_vignette("hba1c")
        row_inputs = inputs_df.iloc[0].to_dict()
        result = prevent_hba1c_single(**row_inputs)
        assert_series_close(pd.Series(result), expected_df.iloc[0])

    def test_batch_matches_r(self):
        inputs_df, expected_df = load_vignette("hba1c")
        actual_df = prevent_hba1c_batch(inputs_df)
        assert_frames_close(actual_df, expected_df)


class TestPreventHba1cMissingOptional:
    def test_nan_hba1c_produces_finite_output(self):
        r = prevent_hba1c_single(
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
            hba1c=np.nan,
        )
        for v in r.values():
            assert not pd.isna(v)
