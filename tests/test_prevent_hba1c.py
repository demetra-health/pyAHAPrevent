"""Tests for prevent_hba1c function."""

import numpy as np

from pyahaprevent import prevent_hba1c


class TestPreventHba1c:
    """Tests for prevent_hba1c function."""

    def test_hba1c_model_input(self):
        """Test hba1c model with all parameters."""
        result = prevent_hba1c(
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
            hba1c=5.5,
        )
        assert len(result) == 1
        assert all(
            col in result.columns
            for col in [
                "prevent_hba1c_10yr_CVD",
                "prevent_hba1c_10yr_ASCVD",
                "prevent_hba1c_10yr_HF",
                "prevent_hba1c_30yr_CVD",
                "prevent_hba1c_30yr_ASCVD",
                "prevent_hba1c_30yr_HF",
            ]
        )

    def test_hba1c_missing_nan(self):
        """Test hba1c model with missing hba1c."""
        result = prevent_hba1c(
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
        assert len(result) == 1

    def test_vectorized_hba1c(self):
        """Test hba1c model with arrays."""
        result = prevent_hba1c(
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
            hba1c=[5.5, 6.5],
        )
        assert len(result) == 2
