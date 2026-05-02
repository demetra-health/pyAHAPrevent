"""Post-computation NaN masking for AHA PREVENT equations.

Implements every row of the validation table in spec 01 §7.1 / spec 03 table.
R behavior is preserved exactly: out-of-range or missing values produce NaN
for specific output cells. No exception is raised for numerical violations.

All checks are fully vectorized (numpy boolean masks).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# Output column short names (the 6 outcomes computed by every model).
_CVD_ASCVD_COLS = ("10yr_CVD", "10yr_ASCVD", "30yr_CVD", "30yr_ASCVD")
_HF_COLS = ("10yr_HF", "30yr_HF")
_TEN_YR_COLS = ("10yr_CVD", "10yr_ASCVD", "10yr_HF")
_THIRTY_YR_COLS = ("30yr_CVD", "30yr_ASCVD", "30yr_HF")
_ALL_COLS = _TEN_YR_COLS + _THIRTY_YR_COLS

# SDI is a decile (integer 1..10); any other non-NaN value is rejected.
_VALID_SDI_VALUES = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)


def _not_in_01(arr: np.ndarray) -> np.ndarray:
    """True where value is NaN or not strictly equal to 0 or 1."""
    return np.isnan(arr) | ((arr != 0.0) & (arr != 1.0))


def _apply(df: pd.DataFrame, mask: np.ndarray, cols) -> None:
    """Set df[col] = NaN where mask is True, for each col in cols. In-place."""
    if not mask.any():
        return
    for col in cols:
        if col in df.columns:
            df.loc[mask, col] = np.nan


def apply_masks(
    df: pd.DataFrame,
    *,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    bmi: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    uacr: Optional[np.ndarray] = None,
    hba1c: Optional[np.ndarray] = None,
    sdi: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Apply all validation masks from spec 03 §"Complete Validation Rules".

    Operates in place on df and returns it for chaining. Column names in df
    are the short form (e.g. '10yr_CVD'); the caller is responsible for any
    prefixing (e.g. 'prevent_base_').
    """
    df = df.reset_index(drop=True)

    # Rule 1: sex not in {0, 1} -> ALL NaN.
    _apply(df, _not_in_01(sex), _ALL_COLS)

    # Rule 2: age NaN or < 30 or > 79 -> ALL NaN.
    bad_age = np.isnan(age) | (age < 30.0) | (age > 79.0)
    _apply(df, bad_age, _ALL_COLS)

    # Rule 3: 59 < age <= 79 -> 30yr NaN only. age>79 already masked by rule 2.
    # Use nan-safe comparison; NaN-age rows are already fully masked.
    with np.errstate(invalid="ignore"):
        age_band_30 = (~np.isnan(age)) & (age > 59.0) & (age <= 79.0)
    _apply(df, age_band_30, _THIRTY_YR_COLS)

    # Rule 4: tc NaN or out of [130, 320] -> CVD+ASCVD NaN.
    bad_tc = np.isnan(tc) | (tc < 130.0) | (tc > 320.0)
    _apply(df, bad_tc, _CVD_ASCVD_COLS)

    # Rule 5: hdl NaN or out of [20, 100] -> CVD+ASCVD NaN.
    bad_hdl = np.isnan(hdl) | (hdl < 20.0) | (hdl > 100.0)
    _apply(df, bad_hdl, _CVD_ASCVD_COLS)

    # Rule 6: sbp NaN or out of [90, 200] -> ALL NaN.
    bad_sbp = np.isnan(sbp) | (sbp < 90.0) | (sbp > 200.0)
    _apply(df, bad_sbp, _ALL_COLS)

    # Rule 7: dm not in {0, 1} -> ALL NaN.
    _apply(df, _not_in_01(dm), _ALL_COLS)

    # Rule 8: smoking not in {0, 1} -> ALL NaN.
    _apply(df, _not_in_01(smoking), _ALL_COLS)

    # Rule 9: egfr NaN or <= 0 -> ALL NaN.
    bad_egfr = np.isnan(egfr) | (egfr <= 0.0)
    _apply(df, bad_egfr, _ALL_COLS)

    # Rule 10: bptreat not in {0, 1} -> ALL NaN.
    _apply(df, _not_in_01(bptreat), _ALL_COLS)

    # Rule 11: statin not in {0, 1} -> CVD+ASCVD NaN.
    _apply(df, _not_in_01(statin), _CVD_ASCVD_COLS)

    # Rule 12: bmi NaN or out of [18.5, 40) -> HF NaN.
    bad_bmi = np.isnan(bmi) | (bmi < 18.5) | (bmi >= 40.0)
    _apply(df, bad_bmi, _HF_COLS)

    # Rules 13-15: optional add-on range checks. NaN values are ALLOWED here
    # (they trigger the missing-coefficient path); only present but invalid
    # values produce all-NaN output.
    if uacr is not None:
        bad_uacr = (~np.isnan(uacr)) & (uacr < 0.0)
        _apply(df, bad_uacr, _ALL_COLS)

    if hba1c is not None:
        bad_hba1c = (~np.isnan(hba1c)) & (hba1c <= 0.0)
        _apply(df, bad_hba1c, _ALL_COLS)

    if sdi is not None:
        sdi_present = ~np.isnan(sdi)
        sdi_in_range = np.isin(sdi, _VALID_SDI_VALUES)
        bad_sdi = sdi_present & (~sdi_in_range)
        _apply(df, bad_sdi, _ALL_COLS)

    return df
