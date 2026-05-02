"""Core vectorized log-odds and risk computation for AHA PREVENT.

Given standardized term arrays for N patients and a model identifier, computes
all 6 outcome risks in a fully vectorized manner (no per-patient Python loop).

Sex branching is implemented via a boolean mask: we compute the full N-row
result using female coefficients AND using male coefficients, then select
element-wise with np.where.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from pyahaprevent.coefficients import get_coefficients

MODEL_ADDONS: Dict[str, Tuple[str, ...]] = {
    "base": (),
    "uacr": ("uacr",),
    "hba1c": ("hba1c",),
    "sdi": ("sdi",),
    "full": ("uacr", "hba1c", "sdi"),
}

_OUTCOMES = ("10yr_CVD", "10yr_ASCVD", "10yr_HF", "30yr_CVD", "30yr_ASCVD", "30yr_HF")


def logor_to_risk(logor: np.ndarray) -> np.ndarray:
    """Convert log-odds to risk percent: 100 * exp(x) / (1 + exp(x))."""
    return 100.0 * np.exp(logor) / (1.0 + np.exp(logor))


def _cvd_ascvd_logor(
    coeff: Dict[str, float],
    terms: Dict[str, np.ndarray],
    is_ascvd: bool,
    is_30yr: bool,
) -> np.ndarray:
    """Compute log-odds for one CVD or ASCVD outcome (10yr or 30yr)."""
    nonhdl = terms["nonhdl_ascvd"] if is_ascvd else terms["nonhdl_cvd"]
    age_std = terms["age_std"]
    hdl_std = terms["hdl_std"]
    sbp_high = terms["sbp_high"]
    egfr_low = terms["egfr_low"]

    logor = (
        coeff["intercept"]
        + coeff["age"] * age_std
        + coeff["nonhdl"] * nonhdl
        + coeff["hdl"] * hdl_std
        + coeff["sbp_low"] * terms["sbp_low"]
        + coeff["sbp_high"] * sbp_high
        + coeff["dm"] * terms["dm"]
        + coeff["smoking"] * terms["smoking"]
        + coeff["egfr_low"] * egfr_low
        + coeff["egfr_high"] * terms["egfr_high"]
        + coeff["bptreat"] * terms["bptreat"]
        + coeff["statin"] * terms["statin"]
        + coeff["bptreat_sbp"] * terms["bptreat"] * sbp_high
        + coeff["statin_nonhdl"] * terms["statin"] * nonhdl
        + coeff["age_nonhdl"] * age_std * nonhdl
        + coeff["age_hdl"] * age_std * hdl_std
        + coeff["age_sbp"] * age_std * sbp_high
        + coeff["age_dm"] * age_std * terms["dm"]
        + coeff["age_smoking"] * age_std * terms["smoking"]
        + coeff["age_egfr"] * age_std * egfr_low
    )
    if is_30yr:
        logor = logor + coeff["age_sq"] * terms["age_std_sq"]
    return logor


def _hf_logor(
    coeff: Dict[str, float],
    terms: Dict[str, np.ndarray],
    is_30yr: bool,
) -> np.ndarray:
    """Compute log-odds for a Heart Failure outcome (10yr or 30yr)."""
    age_std = terms["age_std"]
    sbp_high = terms["sbp_high"]
    egfr_low = terms["egfr_low"]
    bmi_high = terms["bmi_high"]

    logor = (
        coeff["intercept"]
        + coeff["age"] * age_std
        + coeff["sbp_low"] * terms["sbp_low"]
        + coeff["sbp_high"] * sbp_high
        + coeff["dm"] * terms["dm"]
        + coeff["smoking"] * terms["smoking"]
        + coeff["bmi_low"] * terms["bmi_low"]
        + coeff["bmi_high"] * bmi_high
        + coeff["egfr_low"] * egfr_low
        + coeff["egfr_high"] * terms["egfr_high"]
        + coeff["bptreat"] * terms["bptreat"]
        + coeff["bptreat_sbp"] * terms["bptreat"] * sbp_high
        + coeff["age_sbp"] * age_std * sbp_high
        + coeff["age_dm"] * age_std * terms["dm"]
        + coeff["age_smoking"] * age_std * terms["smoking"]
        + coeff["age_bmi"] * age_std * bmi_high
        + coeff["age_egfr"] * age_std * egfr_low
    )
    if is_30yr:
        logor = logor + coeff["age_sq"] * terms["age_std_sq"]
    return logor


def _apply_addons(
    logor: np.ndarray,
    coeff: Dict[str, float],
    terms: Dict[str, np.ndarray],
    addons: Iterable[str],
) -> np.ndarray:
    """Add contribution of each configured add-on (uacr/hba1c/sdi).

    For each add-on, patients whose value is NaN receive the "missing"
    constant; others receive the standard term. Uses np.where so both paths
    stay vectorized.
    """
    for addon in addons:
        if addon == "uacr":
            present = coeff["uacr"] * terms["log_uacr"]
            logor = logor + np.where(
                terms["uacr_is_nan"], coeff["uacr_missing"], present
            )
        elif addon == "hba1c":
            present = (
                coeff["hba1c_dm"] * terms["hba1c_dm"]
                + coeff["hba1c_nodm"] * terms["hba1c_nodm"]
            )
            logor = logor + np.where(
                terms["hba1c_is_nan"], coeff["hba1c_missing"], present
            )
        elif addon == "sdi":
            present = (
                coeff["sdi_term1"] * terms["sdi_t1"]
                + coeff["sdi_term2"] * terms["sdi_t2"]
            )
            logor = logor + np.where(terms["sdi_is_nan"], coeff["sdi_missing"], present)
        else:
            raise ValueError(f"Unknown add-on '{addon}'")
    return logor


def _compute_for_sex(
    model: str, sex_value: int, terms: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Compute all 6 outcome risk arrays assuming every patient has sex_value."""
    coeffs = get_coefficients(model, sex_value)
    addons = MODEL_ADDONS[model]
    out: Dict[str, np.ndarray] = {}
    for outcome in _OUTCOMES:
        outcome_coeffs = coeffs[outcome]
        is_30yr = outcome.startswith("30yr")
        if outcome.endswith("_HF"):
            logor = _hf_logor(outcome_coeffs, terms, is_30yr=is_30yr)
        else:
            is_ascvd = outcome.endswith("_ASCVD")
            logor = _cvd_ascvd_logor(
                outcome_coeffs, terms, is_ascvd=is_ascvd, is_30yr=is_30yr
            )
        logor = _apply_addons(logor, outcome_coeffs, terms, addons)
        out[outcome] = logor_to_risk(logor)
    return out


def compute_risks(model: str, terms: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute all 6 outcome risks for N patients, vectorized.

    Returns a DataFrame with N rows and 6 columns (short outcome names).
    Column prefixing (prevent_{model}_) is done by the caller in api.py.
    """
    if model not in MODEL_ADDONS:
        raise ValueError(f"Unknown model '{model}'")

    female = _compute_for_sex(model, sex_value=1, terms=terms)
    male = _compute_for_sex(model, sex_value=0, terms=terms)

    sex = terms["sex"]
    is_female = sex == 1.0

    columns: Dict[str, np.ndarray] = {}
    for outcome in _OUTCOMES:
        columns[outcome] = np.where(is_female, female[outcome], male[outcome])

    return pd.DataFrame(columns)
