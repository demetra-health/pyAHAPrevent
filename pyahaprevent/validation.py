"""Post-computation NaN masking for AHA PREVENT equations.

Per spec section 9.1-9.2:
- Missing HDL or statin produces NaN for CVD/ASCVD outcomes
  (not HF which doesn't use cholesterol)
- Missing BMI produces NaN for HF outcomes (not CVD/ASCVD which don't use BMI)
"""

import numpy as np
import pandas as pd


def mask_invalid_base(
    df: pd.DataFrame,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    bmi: np.ndarray,
) -> pd.DataFrame:
    """Mask invalid results for base model."""
    hdl_missing = np.isnan(hdl)
    statin_missing = np.isnan(statin)
    bmi_missing = np.isnan(bmi)

    for col in df.columns:
        if "_CVD" in col or "_ASCVD" in col:
            mask = hdl_missing | statin_missing
            df.loc[mask, col] = np.nan
        elif "_HF" in col:
            mask = bmi_missing
            df.loc[mask, col] = np.nan

    return df


def mask_invalid_full(
    df: pd.DataFrame,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    bmi: np.ndarray,
    uacr: np.ndarray,
    hba1c: np.ndarray,
    sdi: np.ndarray,
) -> pd.DataFrame:
    """Mask invalid results for full model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_uacr(
    df: pd.DataFrame,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    bmi: np.ndarray,
    uacr: np.ndarray,
) -> pd.DataFrame:
    """Mask invalid results for UACR model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_hba1c(
    df: pd.DataFrame,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    bmi: np.ndarray,
    hba1c: np.ndarray,
) -> pd.DataFrame:
    """Mask invalid results for HbA1c model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_sdi(
    df: pd.DataFrame,
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
    bmi: np.ndarray,
    sdi: np.ndarray,
) -> pd.DataFrame:
    """Mask invalid results for SDI model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )
