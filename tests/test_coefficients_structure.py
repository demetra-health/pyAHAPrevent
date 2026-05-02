"""Structural validation of coefficient YAML files.

Verifies every (model, sex, outcome) combination has exactly the expected
set of coefficient keys. Runs fast, has no external dependencies, and
catches any accidental key drops, renames, or typos in YAML edits.
"""

from __future__ import annotations

import pytest

from pyahaprevent.coefficients import get_coefficients

_MODELS = ("base", "uacr", "hba1c", "sdi", "full")
_SEXES = (0, 1)
_OUTCOMES_10YR = ("10yr_CVD", "10yr_ASCVD", "10yr_HF")
_OUTCOMES_30YR = ("30yr_CVD", "30yr_ASCVD", "30yr_HF")
_ALL_OUTCOMES = _OUTCOMES_10YR + _OUTCOMES_30YR

_CVD_ASCVD_10YR_KEYS = {
    "intercept",
    "age",
    "nonhdl",
    "hdl",
    "sbp_low",
    "sbp_high",
    "dm",
    "smoking",
    "egfr_low",
    "egfr_high",
    "bptreat",
    "statin",
    "bptreat_sbp",
    "statin_nonhdl",
    "age_nonhdl",
    "age_hdl",
    "age_sbp",
    "age_dm",
    "age_smoking",
    "age_egfr",
}
_CVD_ASCVD_30YR_KEYS = _CVD_ASCVD_10YR_KEYS | {"age_sq"}

_HF_10YR_KEYS = {
    "intercept",
    "age",
    "sbp_low",
    "sbp_high",
    "dm",
    "smoking",
    "bmi_low",
    "bmi_high",
    "egfr_low",
    "egfr_high",
    "bptreat",
    "bptreat_sbp",
    "age_sbp",
    "age_dm",
    "age_smoking",
    "age_bmi",
    "age_egfr",
}
_HF_30YR_KEYS = _HF_10YR_KEYS | {"age_sq"}

_ADDON_KEYS = {
    "uacr": {"uacr", "uacr_missing"},
    "hba1c": {"hba1c_dm", "hba1c_nodm", "hba1c_missing"},
    "sdi": {"sdi_term1", "sdi_term2", "sdi_missing"},
}
_MODEL_ADDONS = {
    "base": set(),
    "uacr": _ADDON_KEYS["uacr"],
    "hba1c": _ADDON_KEYS["hba1c"],
    "sdi": _ADDON_KEYS["sdi"],
    "full": _ADDON_KEYS["uacr"] | _ADDON_KEYS["hba1c"] | _ADDON_KEYS["sdi"],
}


def _expected_keys(model: str, outcome: str) -> set:
    if outcome.endswith("_HF"):
        base = _HF_30YR_KEYS if outcome.startswith("30yr") else _HF_10YR_KEYS
    else:
        base = (
            _CVD_ASCVD_30YR_KEYS if outcome.startswith("30yr") else _CVD_ASCVD_10YR_KEYS
        )
    return base | _MODEL_ADDONS[model]


_CASES = [(m, s, o) for m in _MODELS for s in _SEXES for o in _ALL_OUTCOMES]


@pytest.mark.parametrize("model,sex,outcome", _CASES)
def test_yaml_has_expected_keys(model: str, sex: int, outcome: str) -> None:
    """Every outcome must have exactly the expected set of coefficient keys."""
    coeffs = get_coefficients(model, sex)
    assert outcome in coeffs, f"Outcome {outcome} missing from {model}/sex={sex}"
    actual = set(coeffs[outcome].keys())
    expected = _expected_keys(model, outcome)
    missing = expected - actual
    extra = actual - expected
    assert not missing and not extra, (
        f"{model}/sex={sex}/{outcome} key set mismatch.\n"
        f"  Missing: {sorted(missing)}\n"
        f"  Extra:   {sorted(extra)}"
    )


def test_all_six_outcomes_present() -> None:
    """Every (model, sex) combination must define all six outcomes."""
    for model in _MODELS:
        for sex in _SEXES:
            coeffs = get_coefficients(model, sex)
            assert set(coeffs.keys()) == set(_ALL_OUTCOMES), (
                f"{model}/sex={sex} outcome set is {sorted(coeffs.keys())}, "
                f"expected {sorted(_ALL_OUTCOMES)}"
            )
