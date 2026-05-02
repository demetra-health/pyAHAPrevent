"""Numerical tests for the base + SDI model against R vignette ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import prevent_sdi_batch, prevent_sdi_single
from tests.vignette_utils import (
    assert_frames_close,
    assert_series_close,
    load_vignette,
)


class TestPreventSdiVignette:
    def test_single_matches_r(self):
        inputs_df, expected_df = load_vignette("sdi")
        row_inputs = inputs_df.iloc[0].to_dict()
        result = prevent_sdi_single(**row_inputs)
        assert_series_close(pd.Series(result), expected_df.iloc[0])

    def test_batch_matches_r(self):
        inputs_df, expected_df = load_vignette("sdi")
        actual_df = prevent_sdi_batch(inputs_df)
        assert_frames_close(actual_df, expected_df)


class TestPreventSdiMissingOptional:
    def test_nan_sdi_produces_finite_output(self):
        r = prevent_sdi_single(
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
            sdi=np.nan,
        )
        for v in r.values():
            assert not pd.isna(v)
