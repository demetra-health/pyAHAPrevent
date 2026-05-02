"""Unit tests for pyahaprevent.core and pyahaprevent.coefficients.

Covers defensive error branches that are unreachable through the public API
and a small set of direct assertions on ``logor_to_risk``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyahaprevent.coefficients import get_coefficients
from pyahaprevent.core import _apply_addons, compute_risks, logor_to_risk


class TestLogorToRisk:
    """Direct unit tests for the sigmoid-based risk conversion."""

    def test_zero_logor_is_50_percent(self):
        assert np.isclose(logor_to_risk(np.array([0.0]))[0], 50.0)

    def test_large_positive_approaches_100(self):
        assert logor_to_risk(np.array([10.0]))[0] > 99.99
        assert logor_to_risk(np.array([10.0]))[0] < 100.0

    def test_large_negative_approaches_0(self):
        assert logor_to_risk(np.array([-10.0]))[0] > 0.0
        assert logor_to_risk(np.array([-10.0]))[0] < 0.01

    def test_vectorized(self):
        # Use large finite values: the sigmoid form 100*exp(x)/(1+exp(x))
        # numerically saturates well below inf, and in real use log-odds
        # from PREVENT coefficients are always finite.
        logor = np.array([-30.0, 0.0, 30.0])
        risk = logor_to_risk(logor)
        assert risk[0] >= 0.0 and risk[0] < 1e-10
        assert np.isclose(risk[1], 50.0)
        assert risk[2] <= 100.0 and risk[2] > 100.0 - 1e-10

    def test_symmetry(self):
        # logor_to_risk(x) + logor_to_risk(-x) == 100 for any finite x
        xs = np.array([-3.5, -1.0, 0.0, 1.0, 3.5])
        assert np.allclose(logor_to_risk(xs) + logor_to_risk(-xs), 100.0)


class TestComputeRisksErrors:
    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            compute_risks("nonsense", terms={})


class TestApplyAddonsErrors:
    def test_unknown_addon_raises(self):
        # The add-on dispatcher should refuse an unrecognized name.
        fake_coeff = {"intercept": 0.0}
        fake_terms = {"log_uacr": np.array([1.0]), "uacr_is_nan": np.array([False])}
        with pytest.raises(ValueError, match="Unknown add-on"):
            _apply_addons(np.array([0.0]), fake_coeff, fake_terms, addons=("bogus",))


class TestGetCoefficientsErrors:
    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_coefficients("nonsense", sex=0)

    def test_unknown_sex_raises(self):
        with pytest.raises(ValueError, match="Unknown sex code"):
            get_coefficients("base", sex=2)

    def test_known_model_and_sex(self):
        coeffs = get_coefficients("base", sex=1)
        assert "10yr_CVD" in coeffs
        assert "30yr_HF" in coeffs
