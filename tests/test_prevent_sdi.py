"""Tests for prevent_sdi_single and prevent_sdi_batch functions."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_sdi_single, prevent_sdi_batch


class TestPreventSdiSingle:
    """Tests for prevent_sdi_single returning Dict."""

    def test_sdi_model_input(self):
        """Test sdi model with all parameters."""
        result = prevent_sdi_single(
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
            sdi=5,
        )
        assert isinstance(result, dict)
        assert len(result) == 6

    def test_sdi_missing_nan(self):
        """Test sdi model with missing sdi."""
        result = prevent_sdi_single(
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
        assert isinstance(result, dict)


class TestPreventSdiBatch:
    """Tests for prevent_sdi_batch with DataFrame input."""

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
                "sdi": [5, 8],
            }
        )
        result = prevent_sdi_batch(df)
        assert len(result) == 2

    def test_batch_missing_columns(self):
        """Test batch raises error for missing columns."""
        df = pd.DataFrame({"sex": [1], "age": [45]})
        try:
            prevent_sdi_batch(df)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Missing required columns" in str(e)
