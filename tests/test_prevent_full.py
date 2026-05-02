"""Tests for prevent_full function."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_full


class TestPreventFull:
    """Tests for prevent_full function."""

    def test_full_model_input(self):
        """Test full model with all parameters."""
        result = prevent_full(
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
        assert len(result) == 1
        assert all(
            col in result.columns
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
        result = prevent_full(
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
        assert len(result) == 1
        row = result.iloc[0]
        assert all(not pd.isna(val) for val in row)

    def test_vectorized_full(self):
        """Test full model with arrays."""
        result = prevent_full(
            sex=[1, 0],
            age=[45, 55],
            tc=[200, 240],
            hdl=[60, 50],
            sbp=[120, 140],
            dm=[1, 0],
            smoking=[0, 1],
            bmi=[25, 30],
            egfr=[95, 85],
            bptreat=[0, 1],
            statin=[0, 1],
            uacr=[10, 20],
            hba1c=[5.5, 6.5],
            sdi=[5, 8],
        )
        assert len(result) == 2
