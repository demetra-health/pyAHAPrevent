"""Tests for prevent_full_single and prevent_full_batch functions."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_full_single, prevent_full_batch


class TestPreventFullSingle:
    """Tests for prevent_full_single returning Dict."""

    def test_full_model_input(self):
        """Test full model with all parameters."""
        result = prevent_full_single(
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
            uacr=10,
            hba1c=5.5,
            sdi=5,
        )
        assert isinstance(result, dict)
        assert len(result) == 6
        assert all(
            col in result.keys()
            for col in [
                "prevent_full_10yr_CVD",
                "prevent_full_10yr_ASCVD",
                "prevent_full_10yr_HF",
                "prevent_full_30yr_CVD",
                "prevent_full_30yr_ASCVD",
                "prevent_full_30yr_HF",
            ]
        )

    def test_full_model_with_nan_optional(self):
        """Test full model with NaN optional parameters."""
        result = prevent_full_single(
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
        assert isinstance(result, dict)
        assert all(not pd.isna(val) for val in result.values())


class TestPreventFullBatch:
    """Tests for prevent_full_batch with DataFrame input."""

    def test_batch_input(self):
        """Test batch with DataFrame input."""
        df = pd.DataFrame(
            {
                "sex": [1, 0],
                "age": [45, 55],
                "tc": [200, 240],
                "hdl": [60, 50],
                "sbp": [120, 140],
                "dm": [1, 0],
                "smoking": [0, 1],
                "bmi": [25, 30],
                "egfr": [95, 85],
                "bptreat": [0, 1],
                "statin": [0, 1],
                "uacr": [10, 20],
                "hba1c": [5.5, 6.5],
                "sdi": [5, 8],
            }
        )
        result = prevent_full_batch(df)
        assert len(result) == 2

    def test_batch_missing_columns(self):
        """Test batch raises error for missing columns."""
        df = pd.DataFrame({"sex": [1], "age": [45]})
        try:
            prevent_full_batch(df)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Missing required columns" in str(e)
