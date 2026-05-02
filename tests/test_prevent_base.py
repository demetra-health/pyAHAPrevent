"""Numerical tests for the base model against the R vignette ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyahaprevent import prevent_base_batch, prevent_base_single
from tests.vignette_utils import (
    assert_frames_close,
    assert_series_close,
    load_vignette,
)


class TestPreventBaseVignette:
    """Verify base-model predictions match R vignette output to rtol=1e-4."""

    def test_single_matches_r(self):
        inputs_df, expected_df = load_vignette("base")
        row_inputs = inputs_df.iloc[0].to_dict()
        result = prevent_base_single(**row_inputs)
        actual = pd.Series(result)
        assert_series_close(actual, expected_df.iloc[0])

    def test_batch_matches_r(self):
        inputs_df, expected_df = load_vignette("base")
        actual_df = prevent_base_batch(inputs_df)
        assert_frames_close(actual_df, expected_df)


class TestPreventBaseReturnShape:
    """Basic contract checks."""

    def test_single_returns_dict_with_6_keys(self):
        result = prevent_base_single(
            sex=1,
            age=45,
            tc=200,
            hdl=60,
            sbp=120,
            dm=1,
            smoking=0,
            bmi=25,
            egfr=95,
            bptreat=0,
            statin=0,
        )
        assert isinstance(result, dict)
        assert set(result.keys()) == {
            "prevent_base_10yr_CVD",
            "prevent_base_10yr_ASCVD",
            "prevent_base_10yr_HF",
            "prevent_base_30yr_CVD",
            "prevent_base_30yr_ASCVD",
            "prevent_base_30yr_HF",
        }

    def test_batch_raises_on_missing_columns(self):
        df = pd.DataFrame({"sex": [1], "age": [45]})
        try:
            prevent_base_batch(df)
            assert False, "Expected ValueError"
        except ValueError as exc:
            assert "Missing required columns" in str(exc)


class TestPreventBaseMissingValues:
    """Verify spec-01 §7 NaN propagation for missing inputs."""

    def test_missing_bmi_returns_nan_for_hf(self):
        r = prevent_base_single(
            sex=1,
            age=39,
            tc=190,
            hdl=50,
            sbp=110,
            dm=0,
            smoking=0,
            bmi=np.nan,
            egfr=120,
            bptreat=0,
            statin=0,
        )
        assert pd.isna(r["prevent_base_10yr_HF"])
        assert pd.isna(r["prevent_base_30yr_HF"])
        assert not pd.isna(r["prevent_base_10yr_CVD"])
        assert not pd.isna(r["prevent_base_10yr_ASCVD"])

    def test_missing_hdl_statin_returns_nan_for_cvd_ascvd(self):
        r = prevent_base_single(
            sex=0,
            age=58,
            tc=230,
            hdl=np.nan,
            sbp=150,
            dm=0,
            smoking=0,
            bmi=35,
            egfr=45,
            bptreat=1,
            statin=np.nan,
        )
        for col in (
            "prevent_base_10yr_CVD",
            "prevent_base_10yr_ASCVD",
            "prevent_base_30yr_CVD",
            "prevent_base_30yr_ASCVD",
        ):
            assert pd.isna(r[col])
        assert not pd.isna(r["prevent_base_10yr_HF"])
        assert not pd.isna(r["prevent_base_30yr_HF"])
