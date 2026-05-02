"""Tests for vectorized inputs."""

import numpy as np

from pyahaprevent import prevent_base


class TestVectorizedInputs:
    """Tests for vectorized input handling."""

    def test_scalar_broadcast(self):
        """Test scalar broadcast with array inputs."""
        result = prevent_base(
            sex=1,
            age=[45, 50, 55],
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
        assert len(result) == 3

    def test_mixed_scalars_arrays(self):
        """Test mixed scalar and array inputs."""
        result = prevent_base(
            sex=[1, 0, 1],
            age=45,
            tc=[200, 220, 240],
            hdl=60,
            sbp=[120, 130, 140],
            dm=1,
            smoking=0,
            bmi=25,
            egfr=95,
            bptreat=0,
            statin=0,
        )
        assert len(result) == 3

    def test_numpy_arrays(self):
        """Test with numpy array inputs."""
        result = prevent_base(
            sex=np.array([1, 0]),
            age=np.array([45, 50]),
            tc=np.array([200, 220]),
            hdl=np.array([60, 50]),
            sbp=np.array([120, 130]),
            dm=np.array([1, 0]),
            smoking=np.array([0, 1]),
            bmi=np.array([25, 30]),
            egfr=np.array([95, 85]),
            bptreat=np.array([0, 1]),
            statin=np.array([0, 1]),
        )
        assert len(result) == 2
