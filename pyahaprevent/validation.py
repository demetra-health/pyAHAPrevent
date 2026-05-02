"""Post-computation NaN masking for AHA PREVENT equations.

Per spec section 9.1-9.2:
- Missing HDL or statin produces NaN for CVD/ASCVD outcomes
  (not HF which doesn't use cholesterol)
- Missing BMI produces NaN for HF outcomes (not CVD/ASCVD which don't use BMI)
"""

import numpy as np


def mask_invalid_base(
    df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
):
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
    df,
    sex,
    age,
    tc,
    hdl,
    sbp,
    dm,
    smoking,
    egfr,
    bptreat,
    statin,
    bmi,
    uacr,
    hba1c,
    sdi,
):
    """Mask invalid results for full model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_uacr(
    df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi, uacr
):
    """Mask invalid results for UACR model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_hba1c(
    df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi, hba1c
):
    """Mask invalid results for HbA1c model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )


def mask_invalid_sdi(
    df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi, sdi
):
    """Mask invalid results for SDI model."""
    return mask_invalid_base(
        df, sex, age, tc, hdl, sbp, dm, smoking, egfr, bptreat, statin, bmi
    )
