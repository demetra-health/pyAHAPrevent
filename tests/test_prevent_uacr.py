"""Numerical tests for the base + UACR model against R vignette ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import prevent_uacr_batch, prevent_uacr_single
from tests.vignette_utils import (
    assert_frames_close,
    assert_series_close,
    load_vignette,
)


class TestPreventUacrVignette:
    def test_single_matches_r(self):
        inputs_df, expected_df = load_vignette("uacr")
        row_inputs = inputs_df.iloc[0].to_dict()
        result = prevent_uacr_single(**row_inputs)
        assert_series_close(pd.Series(result), expected_df.iloc[0])

    def test_batch_matches_r(self):
        inputs_df, expected_df = load_vignette("uacr")
        actual_df = prevent_uacr_batch(inputs_df)
        assert_frames_close(actual_df, expected_df)


class TestPreventUacrMissingOptional:
    def test_nan_uacr_produces_finite_output(self):
        # With uacr=NaN, the missing-coefficient path is used, yielding a
        # deterministic finite value for a valid patient.
        r = prevent_uacr_single(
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
        )
        for v in r.values():
            assert not pd.isna(v)


class TestPreventUacrBatchSchema:
    def test_missing_uacr_column_raises(self):
        df = pd.DataFrame(
            {
                "sex": [1],
                "age": [45],
                "tc": [200],
                "hdl": [60],
                "sbp": [120],
                "dm": [1],
                "smoking": [0],
                "bmi": [25],
                "egfr": [95],
                "bptreat": [0],
                "statin": [0],  # no uacr column
            }
        )
        try:
            prevent_uacr_batch(df)
            assert False, "Expected ValueError"
        except ValueError as exc:
            assert "uacr" in str(exc)
