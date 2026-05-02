"""Tests for prevent_uacr function."""

import numpy as np

from pyahaprevent import prevent_uacr


class TestPreventUacr:
    """Tests for prevent_uacr function."""

    def test_uacr_model_input(self):
        """Test uacr model with all parameters."""
        result = prevent_uacr(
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
        )
        assert len(result) == 1
        assert all(
            col in result.columns
            for col in [
                "prevent_uacr_10yr_CVD",
                "prevent_uacr_10yr_ASCVD",
                "prevent_uacr_10yr_HF",
                "prevent_uacr_30yr_CVD",
                "prevent_uacr_30yr_ASCVD",
                "prevent_uacr_30yr_HF",
            ]
        )

    def test_uacr_missing_nan(self):
        """Test uacr model with missing uacr."""
        result = prevent_uacr(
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
        assert len(result) == 1

    def test_vectorized_uacr(self):
        """Test uacr model with arrays."""
        result = prevent_uacr(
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
        )
        assert len(result) == 2
