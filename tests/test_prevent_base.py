"""Tests for prevent_base_single and prevent_base_batch functions."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_base_single, prevent_base_batch


class TestPreventBaseSingle:
    """Tests for prevent_base_single returning Dict."""

    def test_female_example(self):
        """Test case with female patient."""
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
        assert len(result) == 6
        assert all(not pd.isna(val) for val in result.values())

    def test_male_example(self):
        """Test case with male patient."""
        result = prevent_base_single(
            sex=0,
            age=50,
            tc=220,
            hdl=50,
            sbp=130,
            dm=0,
            smoking=1,
            bmi=30,
            egfr=85,
            bptreat=1,
            statin=0,
        )
        assert isinstance(result, dict)
        assert len(result) == 6


class TestPreventBaseBatch:
    """Tests for prevent_base_batch with DataFrame input."""

    def test_batch_input(self):
        """Test batch with DataFrame input."""
        df = pd.DataFrame(
            {
                "sex": [1, 0, 1],
                "age": [45, 50, 55],
                "tc": [200, 220, 240],
                "hdl": [60, 50, 55],
                "sbp": [120, 130, 140],
                "dm": [1, 0, 1],
                "smoking": [0, 1, 0],
                "bmi": [25, 30, 28],
                "egfr": [95, 85, 75],
                "bptreat": [0, 1, 0],
                "statin": [0, 1, 0],
            }
        )
        result = prevent_base_batch(df)
        assert len(result) == 3
        assert all(
            col in result.columns
            for col in [
                "prevent_base_10yr_CVD",
                "prevent_base_10yr_ASCVD",
                "prevent_base_10yr_HF",
                "prevent_base_30yr_CVD",
                "prevent_base_30yr_ASCVD",
                "prevent_base_30yr_HF",
            ]
        )

    def test_batch_missing_columns(self):
        """Test batch raises error for missing columns."""
        df = pd.DataFrame({"sex": [1], "age": [45]})
        try:
            prevent_base_batch(df)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Missing required columns" in str(e)


class TestPreventBaseMissingValues:
    """Tests for prevent_base_single with missing values."""

    def test_missing_bmi_hf_nan(self):
        """Test case with missing BMI - HF should be NaN."""
        result = prevent_base_single(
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
        assert pd.isna(result["prevent_base_10yr_HF"])
        assert pd.isna(result["prevent_base_30yr_HF"])
        assert not pd.isna(result["prevent_base_10yr_CVD"])
        assert not pd.isna(result["prevent_base_10yr_ASCVD"])

    def test_missing_hdl_statin_cvd_ascvd_nan(self):
        """Test case with missing HDL/statin - CVD/ASCVD should be NaN."""
        result = prevent_base_single(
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
        assert pd.isna(result["prevent_base_10yr_CVD"])
        assert pd.isna(result["prevent_base_10yr_ASCVD"])
        assert pd.isna(result["prevent_base_30yr_CVD"])
        assert pd.isna(result["prevent_base_30yr_ASCVD"])
        assert not pd.isna(result["prevent_base_10yr_HF"])
        assert not pd.isna(result["prevent_base_30yr_HF"])
