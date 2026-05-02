"""Tests for batch processing with DataFrames."""

import numpy as np
import pandas as pd

from pyahaprevent import prevent_base_batch


class TestBatchProcessing:
    """Tests for batch processing with DataFrame input."""

    def test_batch_multiple_rows(self):
        """Test batch processing with multiple rows."""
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

    def test_batch_numpy_arrays(self):
        """Test batch with numpy array columns."""
        df = pd.DataFrame(
            {
                "sex": np.array([1, 0]),
                "age": np.array([45, 50]),
                "tc": np.array([200, 220]),
                "hdl": np.array([60, 50]),
                "sbp": np.array([120, 130]),
                "dm": np.array([1, 0]),
                "smoking": np.array([0, 1]),
                "bmi": np.array([25, 30]),
                "egfr": np.array([95, 85]),
                "bptreat": np.array([0, 1]),
                "statin": np.array([0, 1]),
            }
        )
        result = prevent_base_batch(df)
        assert len(result) == 2

    def test_batch_empty(self):
        """Test batch with empty DataFrame."""
        df = pd.DataFrame(
            {
                "sex": [],
                "age": [],
                "tc": [],
                "hdl": [],
                "sbp": [],
                "dm": [],
                "smoking": [],
                "bmi": [],
                "egfr": [],
                "bptreat": [],
                "statin": [],
            }
        )
        result = prevent_base_batch(df)
        assert len(result) == 0
