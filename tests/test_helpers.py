"""Tests for helper functions."""

import numpy as np

from pyahaprevent.helpers import adjust_uacr, mmol_conversion, sdicat


class TestMmolConversion:
    """Tests for mmol_conversion function."""

    def test_single_value(self):
        """Test conversion of single value."""
        result = mmol_conversion(200.0)
        expected = 0.02586 * 200.0
        assert np.isclose(result, expected)

    def test_array(self):
        """Test conversion of array."""
        values = np.array([100.0, 200.0, 300.0])
        expected = 0.02586 * values
        result = mmol_conversion(values)
        assert np.allclose(result, expected)

    def test_nan_preserved(self):
        """Test that NaN values are preserved."""
        values = np.array([100.0, np.nan, 200.0])
        result = mmol_conversion(values)
        assert np.isnan(result[1])
        assert np.isclose(result[0], 0.02586 * 100.0)
        assert np.isclose(result[2], 0.02586 * 200.0)


class TestAdjustUacr:
    """Tests for adjust_uacr function."""

    def test_above_threshold(self):
        """Test values >= 0.1 are unchanged."""
        result = adjust_uacr(np.array([0.1, 0.5, 1.0, 10.0]))
        expected = np.array([0.1, 0.5, 1.0, 10.0])
        assert np.allclose(result, expected)

    def test_below_threshold(self):
        """Test values in [0, 0.1) are floored to 0.1."""
        result = adjust_uacr(np.array([0.0, 0.01, 0.05, 0.099]))
        expected = np.array([0.1, 0.1, 0.1, 0.1])
        assert np.allclose(result, expected)

    def test_nan_preserved(self):
        """Test that NaN values are preserved."""
        result = adjust_uacr(np.array([0.05, np.nan, 0.5]))
        assert np.isnan(result[1])
        assert np.isclose(result[0], 0.1)
        assert np.isclose(result[2], 0.5)


class TestSdicat:
    """Tests for sdicat function."""

    def test_deciles_1_3(self):
        """Test deciles 1, 2, 3 map to tertile 0."""
        result = sdicat(np.array([1, 2, 3]))
        expected = np.array([0, 0, 0])
        assert np.allclose(result, expected)

    def test_deciles_4_6(self):
        """Test deciles 4, 5, 6 map to tertile 1."""
        result = sdicat(np.array([4, 5, 6]))
        expected = np.array([1, 1, 1])
        assert np.allclose(result, expected)

    def test_deciles_7_10(self):
        """Test deciles 7, 8, 9, 10 map to tertile 2."""
        result = sdicat(np.array([7, 8, 9, 10]))
        expected = np.array([2, 2, 2, 2])
        assert np.allclose(result, expected)

    def test_nan_preserved(self):
        """Test that NaN values are preserved."""
        result = sdicat(np.array([5, np.nan, 8]))
        assert np.isnan(result[1])
        assert np.isclose(result[0], 1.0)
        assert np.isclose(result[2], 2.0)
