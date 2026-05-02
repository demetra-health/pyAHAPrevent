"""Tests for prevent_uacr_single and prevent_uacr_batch functions."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_uacr_single, prevent_uacr_batch


class TestPreventUacrSingle:
    """Tests for prevent_uacr_single returning Dict."""

    def test_uacr_model_input(self):
        """Test uacr model with all parameters."""
        result = prevent_uacr_single(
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
        assert isinstance(result, dict)
        assert len(result) == 6

    def test_uacr_missing_nan(self):
        """Test uacr model with missing uacr."""
        result = prevent_uacr_single(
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
        assert isinstance(result, dict)


class TestPreventUacrBatch:
    """Tests for prevent_uacr_batch with DataFrame input."""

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
            }
        )
        result = prevent_uacr_batch(df)
        assert len(result) == 2

    def test_batch_missing_columns(self):
        """Test batch raises error for missing columns."""
        df = pd.DataFrame({"sex": [1], "age": [45]})
        try:
            prevent_uacr_batch(df)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Missing required columns" in str(e)
