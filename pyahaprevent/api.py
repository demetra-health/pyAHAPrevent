"""Public API for AHA PREVENT equations.

This module provides the 5 top-level functions for cardiovascular risk prediction:
- prevent_base: Base model (11 parameters)
- prevent_full: Full model (14 parameters)
- prevent_uacr: Model with UACR add-on
- prevent_hba1c: Model with HbA1c add-on
- prevent_sdi: Model with SDI add-on
"""

from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd

from pyahaprevent.equations import get_coefficients, logor_to_risk
from pyahaprevent.helpers import adjust_uacr, mmol_conversion, sdicat
from pyahaprevent.validation import (
    mask_invalid_base,
    mask_invalid_full,
    mask_invalid_hba1c,
    mask_invalid_sdi,
    mask_invalid_uacr,
)

ArrayLike = Union[int, float, list, np.ndarray]


def _prepare_inputs(*args: ArrayLike) -> Tuple[np.ndarray, ...]:
    """Convert inputs to numpy arrays and broadcast."""
    arrays: list[np.ndarray] = []
    max_len = 1

    for arg in args:
        arr = np.array([arg]) if np.isscalar(arg) else np.array(arg, dtype=float)
        arrays.append(arr)
        max_len = max(max_len, len(arr))

    return tuple(
        arr if len(arr) == max_len else np.full(max_len, arr[0]) for arr in arrays
    )


def prevent_base(
    sex: ArrayLike,
    age: ArrayLike,
    tc: ArrayLike,
    hdl: ArrayLike,
    sbp: ArrayLike,
    dm: ArrayLike,
    smoking: ArrayLike,
    bmi: ArrayLike,
    egfr: ArrayLike,
    bptreat: ArrayLike,
    statin: ArrayLike,
) -> pd.DataFrame:
    """Base model for cardiovascular risk prediction."""
    inputs = _prepare_inputs(
        sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin
    )
    (
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        bmi_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
    ) = inputs

    results: Dict[str, np.ndarray] = {
        "prevent_base_10yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_base_10yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_base_10yr_HF": np.full(len(sex_arr), np.nan),
        "prevent_base_30yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_base_30yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_base_30yr_HF": np.full(len(sex_arr), np.nan),
    }

    for i in range(len(sex_arr)):
        sex_i = int(sex_arr[i])
        if np.isnan(sex_i) or sex_i not in [0, 1]:
            continue

        coeffs = get_coefficients("base", sex_i)

        age_i = age_arr[i]
        tc_i = tc_arr[i]
        hdl_i = hdl_arr[i]
        sbp_i = sbp_arr[i]
        dm_i = dm_arr[i]
        smoking_i = smoking_arr[i]
        bmi_i = bmi_arr[i]
        egfr_i = egfr_arr[i]
        bptreat_i = bptreat_arr[i]
        statin_i = statin_arr[i]

        age_std = (age_i - 55) / 10
        age_std_sq = age_std**2
        nonhdl_cvd = mmol_conversion(tc_i - hdl_i) - 3.5
        nonhdl_ascvd = mmol_conversion(tc_i) - mmol_conversion(hdl_i) - 3.5
        hdl_std = (mmol_conversion(hdl_i) - 1.3) / 0.3
        sbp_low = (min(sbp_i, 110) - 110) / 20
        sbp_high = (max(sbp_i, 110) - 130) / 20
        egfr_low = (min(egfr_i, 60) - 60) / (-15)
        egfr_high = (max(egfr_i, 60) - 90) / (-15)
        bmi_low = (min(bmi_i, 30) - 25) / 5
        bmi_high = (max(bmi_i, 30) - 30) / 5

        result_i = _compute_base_outcomes(
            coeffs,
            age_std,
            age_std_sq,
            nonhdl_cvd,
            nonhdl_ascvd,
            hdl_std,
            sbp_low,
            sbp_high,
            dm_i,
            smoking_i,
            bmi_low,
            bmi_high,
            egfr_low,
            egfr_high,
            bptreat_i,
            statin_i,
        )

        for key, value in result_i.items():
            results[key][i] = value

    results_df = pd.DataFrame(results)
    results_df = mask_invalid_base(
        results_df,
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        bmi_arr,
    )
    return results_df


def _compute_base_outcomes(
    coeffs: Dict,
    age_std: float,
    age_std_sq: float,
    nonhdl_cvd: float,
    nonhdl_ascvd: float,
    hdl_std: float,
    sbp_low: float,
    sbp_high: float,
    dm: float,
    smoking: float,
    bmi_low: float,
    bmi_high: float,
    egfr_low: float,
    egfr_high: float,
    bptreat: float,
    statin: float,
) -> Dict[str, float]:
    """Compute all outcomes for base model."""
    result: Dict[str, float] = {}

    for outcome_key, nonhdl_std in [
        ("10yr_CVD", nonhdl_cvd),
        ("10yr_ASCVD", nonhdl_ascvd),
        ("30yr_CVD", nonhdl_cvd),
        ("30yr_ASCVD", nonhdl_ascvd),
    ]:
        for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
            c = coeffs.get(f"{prefix}_{outcome_key.split('_')[1]}", {})
            logor = c.get("intercept", 0.0)
            logor += c.get("age", 0) * age_std
            logor += c.get("nonhdl", 0) * nonhdl_std
            logor += c.get("hdl", 0) * hdl_std
            logor += c.get("sbp_low", 0) * sbp_low
            logor += c.get("sbp_high", 0) * sbp_high
            logor += c.get("dm", 0) * dm
            logor += c.get("smoking", 0) * smoking
            logor += c.get("egfr_low", 0) * egfr_low
            logor += c.get("egfr_high", 0) * egfr_high
            logor += c.get("bptreat", 0) * bptreat
            logor += c.get("statin", 0) * statin
            logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
            logor += c.get("statin_nonhdl", 0) * statin * nonhdl_std
            logor += c.get("age_nonhdl", 0) * age_std * nonhdl_std
            logor += c.get("age_hdl", 0) * age_std * hdl_std
            logor += c.get("age_sbp", 0) * age_std * sbp_high
            logor += c.get("age_dm", 0) * age_std * dm
            logor += c.get("age_smoking", 0) * age_std * smoking
            logor += c.get("age_egfr", 0) * age_std * egfr_low
            if has_age_sq:
                logor += c.get("age_sq", 0) * age_std_sq

            result[f"prevent_base_{prefix}_{outcome_key.split('_')[1]}"] = (
                logor_to_risk(np.array([logor]))[0]
            )

    for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
        c = coeffs.get(f"{prefix}_HF", {})
        logor = c.get("intercept", 0.0)
        logor += c.get("age", 0) * age_std
        logor += c.get("sbp_low", 0) * sbp_low
        logor += c.get("sbp_high", 0) * sbp_high
        logor += c.get("dm", 0) * dm
        logor += c.get("smoking", 0) * smoking
        logor += c.get("bmi_low", 0) * bmi_low
        logor += c.get("bmi_high", 0) * bmi_high
        logor += c.get("egfr_low", 0) * egfr_low
        logor += c.get("egfr_high", 0) * egfr_high
        logor += c.get("bptreat", 0) * bptreat
        logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
        logor += c.get("age_sbp", 0) * age_std * sbp_high
        logor += c.get("age_dm", 0) * age_std * dm
        logor += c.get("age_smoking", 0) * age_std * smoking
        logor += c.get("age_bmi", 0) * age_std * bmi_high
        logor += c.get("age_egfr", 0) * age_std * egfr_low
        if has_age_sq:
            logor += c.get("age_sq", 0) * age_std_sq

        result[f"prevent_base_{prefix}_HF"] = logor_to_risk(np.array([logor]))[0]

    return result


def prevent_full(
    sex: ArrayLike,
    age: ArrayLike,
    tc: ArrayLike,
    hdl: ArrayLike,
    sbp: ArrayLike,
    dm: ArrayLike,
    smoking: ArrayLike,
    bmi: ArrayLike,
    egfr: ArrayLike,
    bptreat: ArrayLike,
    statin: ArrayLike,
    uacr: ArrayLike,
    hba1c: ArrayLike,
    sdi: ArrayLike,
) -> pd.DataFrame:
    """Full model with UACR, HbA1c, and SDI."""
    inputs = _prepare_inputs(
        sex,
        age,
        tc,
        hdl,
        sbp,
        dm,
        smoking,
        bmi,
        egfr,
        bptreat,
        statin,
        uacr,
        hba1c,
        sdi,
    )
    (
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        bmi_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        uacr_arr,
        hba1c_arr,
        sdi_arr,
    ) = inputs

    results: Dict[str, np.ndarray] = {
        "prevent_full_10yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_full_10yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_full_10yr_HF": np.full(len(sex_arr), np.nan),
        "prevent_full_30yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_full_30yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_full_30yr_HF": np.full(len(sex_arr), np.nan),
    }

    for i in range(len(sex_arr)):
        sex_i = int(sex_arr[i])
        if np.isnan(sex_i) or sex_i not in [0, 1]:
            continue

        coeffs = get_coefficients("full", sex_i)

        age_i = age_arr[i]
        tc_i = tc_arr[i]
        hdl_i = hdl_arr[i]
        sbp_i = sbp_arr[i]
        dm_i = dm_arr[i]
        smoking_i = smoking_arr[i]
        bmi_i = bmi_arr[i]
        egfr_i = egfr_arr[i]
        bptreat_i = bptreat_arr[i]
        statin_i = statin_arr[i]
        uacr_i = uacr_arr[i]
        hba1c_i = hba1c_arr[i]
        sdi_i = sdi_arr[i]

        age_std = (age_i - 55) / 10
        age_std_sq = age_std**2
        nonhdl_cvd = mmol_conversion(tc_i - hdl_i) - 3.5
        nonhdl_ascvd = mmol_conversion(tc_i) - mmol_conversion(hdl_i) - 3.5
        hdl_std = (mmol_conversion(hdl_i) - 1.3) / 0.3
        sbp_low = (min(sbp_i, 110) - 110) / 20
        sbp_high = (max(sbp_i, 110) - 130) / 20
        egfr_low = (min(egfr_i, 60) - 60) / (-15)
        egfr_high = (max(egfr_i, 60) - 90) / (-15)
        bmi_low = (min(bmi_i, 30) - 25) / 5
        bmi_high = (max(bmi_i, 30) - 30) / 5

        uacr_adj = adjust_uacr(np.array([uacr_i]))[0]
        uacr_term: float = np.log(uacr_adj) if not np.isnan(uacr_i) else np.nan  # type: ignore[assignment]
        hba1c_dm = (hba1c_i - 5.3) * dm_i if not np.isnan(hba1c_i) else np.nan
        hba1c_nodm = (hba1c_i - 5.3) * (1 - dm_i) if not np.isnan(hba1c_i) else np.nan
        hba1c_term: Tuple[float, float] = (
            (hba1c_dm, hba1c_nodm) if not np.isnan(hba1c_i) else (np.nan, np.nan)
        )  # type: ignore[assignment]
        sdi_cat = sdicat(np.array([sdi_i]))[0]
        sdi_term1 = (2 - sdi_cat) * sdi_cat if not np.isnan(sdi_i) else np.nan
        sdi_term2 = (sdi_cat - 1) * (0.5 * sdi_cat) if not np.isnan(sdi_i) else np.nan
        sdi_term: Tuple[float, float] = (
            (sdi_term1, sdi_term2) if not np.isnan(sdi_i) else (np.nan, np.nan)
        )  # type: ignore[assignment]

        result_i = _compute_full_outcomes(
            coeffs,
            age_std,
            age_std_sq,
            nonhdl_cvd,
            nonhdl_ascvd,
            hdl_std,
            sbp_low,
            sbp_high,
            dm_i,
            smoking_i,
            bmi_low,
            bmi_high,
            egfr_low,
            egfr_high,
            bptreat_i,
            statin_i,
            uacr_term,
            hba1c_term,
            sdi_term,
        )

        for key, value in result_i.items():
            results[key][i] = value

    results_df = pd.DataFrame(results)
    results_df = mask_invalid_full(
        results_df,
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        bmi_arr,
        uacr_arr,
        hba1c_arr,
        sdi_arr,
    )
    return results_df


def _compute_full_outcomes(
    coeffs: Dict,
    age_std: float,
    age_std_sq: float,
    nonhdl_cvd: float,
    nonhdl_ascvd: float,
    hdl_std: float,
    sbp_low: float,
    sbp_high: float,
    dm: float,
    smoking: float,
    bmi_low: float,
    bmi_high: float,
    egfr_low: float,
    egfr_high: float,
    bptreat: float,
    statin: float,
    uacr_term: float,
    hba1c_term: Tuple[float, float],
    sdi_term: Tuple[float, float],
) -> Dict[str, float]:
    """Compute all outcomes for full model."""
    result: Dict[str, float] = {}

    for outcome_key, nonhdl_std in [
        ("10yr_CVD", nonhdl_cvd),
        ("10yr_ASCVD", nonhdl_ascvd),
        ("30yr_CVD", nonhdl_cvd),
        ("30yr_ASCVD", nonhdl_ascvd),
    ]:
        for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
            c = coeffs.get(f"{prefix}_{outcome_key.split('_')[1]}", {})
            logor = c.get("intercept", 0.0)
            logor += c.get("age", 0) * age_std
            logor += c.get("nonhdl", 0) * nonhdl_std
            logor += c.get("hdl", 0) * hdl_std
            logor += c.get("sbp_low", 0) * sbp_low
            logor += c.get("sbp_high", 0) * sbp_high
            logor += c.get("dm", 0) * dm
            logor += c.get("smoking", 0) * smoking
            logor += c.get("egfr_low", 0) * egfr_low
            logor += c.get("egfr_high", 0) * egfr_high
            logor += c.get("bptreat", 0) * bptreat
            logor += c.get("statin", 0) * statin
            logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
            logor += c.get("statin_nonhdl", 0) * statin * nonhdl_std
            logor += c.get("age_nonhdl", 0) * age_std * nonhdl_std
            logor += c.get("age_hdl", 0) * age_std * hdl_std
            logor += c.get("age_sbp", 0) * age_std * sbp_high
            logor += c.get("age_dm", 0) * age_std * dm
            logor += c.get("age_smoking", 0) * age_std * smoking
            logor += c.get("age_egfr", 0) * age_std * egfr_low
            if has_age_sq:
                logor += c.get("age_sq", 0) * age_std_sq

            if uacr_term is not None and not np.isnan(uacr_term):
                logor += c.get("uacr", 0) * uacr_term
            else:
                logor += c.get("uacr_missing", 0)

            if hba1c_term[0] is not None and not np.isnan(hba1c_term[0]):
                logor += c.get("hba1c_dm", 0) * hba1c_term[0]
                logor += c.get("hba1c_nodm", 0) * hba1c_term[1]
            else:
                logor += c.get("hba1c_missing", 0)

            if sdi_term[0] is not None and not np.isnan(sdi_term[0]):
                logor += c.get("sdi_term1", 0) * sdi_term[0]
                logor += c.get("sdi_term2", 0) * sdi_term[1]
            else:
                logor += c.get("sdi_missing", 0)

            result[f"prevent_full_{prefix}_{outcome_key.split('_')[1]}"] = (
                logor_to_risk(np.array([logor]))[0]
            )

    for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
        c = coeffs.get(f"{prefix}_HF", {})
        logor = c.get("intercept", 0.0)
        logor += c.get("age", 0) * age_std
        logor += c.get("sbp_low", 0) * sbp_low
        logor += c.get("sbp_high", 0) * sbp_high
        logor += c.get("dm", 0) * dm
        logor += c.get("smoking", 0) * smoking
        logor += c.get("bmi_low", 0) * bmi_low
        logor += c.get("bmi_high", 0) * bmi_high
        logor += c.get("egfr_low", 0) * egfr_low
        logor += c.get("egfr_high", 0) * egfr_high
        logor += c.get("bptreat", 0) * bptreat
        logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
        logor += c.get("age_sbp", 0) * age_std * sbp_high
        logor += c.get("age_dm", 0) * age_std * dm
        logor += c.get("age_smoking", 0) * age_std * smoking
        logor += c.get("age_bmi", 0) * age_std * bmi_high
        logor += c.get("age_egfr", 0) * age_std * egfr_low
        if has_age_sq:
            logor += c.get("age_sq", 0) * age_std_sq

        if uacr_term is not None and not np.isnan(uacr_term):
            logor += c.get("uacr", 0) * uacr_term
        else:
            logor += c.get("uacr_missing", 0)

        if hba1c_term[0] is not None and not np.isnan(hba1c_term[0]):
            logor += c.get("hba1c_dm", 0) * hba1c_term[0]
            logor += c.get("hba1c_nodm", 0) * hba1c_term[1]
        else:
            logor += c.get("hba1c_missing", 0)

        if sdi_term[0] is not None and not np.isnan(sdi_term[0]):
            logor += c.get("sdi_term1", 0) * sdi_term[0]
            logor += c.get("sdi_term2", 0) * sdi_term[1]
        else:
            logor += c.get("sdi_missing", 0)

        result[f"prevent_full_{prefix}_HF"] = logor_to_risk(np.array([logor]))[0]

    return result


def prevent_uacr(
    sex: ArrayLike,
    age: ArrayLike,
    tc: ArrayLike,
    hdl: ArrayLike,
    sbp: ArrayLike,
    dm: ArrayLike,
    smoking: ArrayLike,
    bmi: ArrayLike,
    egfr: ArrayLike,
    bptreat: ArrayLike,
    statin: ArrayLike,
    uacr: ArrayLike,
) -> pd.DataFrame:
    """Model with UACR add-on."""
    inputs = _prepare_inputs(
        sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, uacr
    )
    (
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        bmi_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        uacr_arr,
    ) = inputs

    results: Dict[str, np.ndarray] = {
        "prevent_uacr_10yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_uacr_10yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_uacr_10yr_HF": np.full(len(sex_arr), np.nan),
        "prevent_uacr_30yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_uacr_30yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_uacr_30yr_HF": np.full(len(sex_arr), np.nan),
    }

    for i in range(len(sex_arr)):
        sex_i = int(sex_arr[i])
        if np.isnan(sex_i) or sex_i not in [0, 1]:
            continue

        coeffs = get_coefficients("uacr", sex_i)

        age_i = age_arr[i]
        tc_i = tc_arr[i]
        hdl_i = hdl_arr[i]
        sbp_i = sbp_arr[i]
        dm_i = dm_arr[i]
        smoking_i = smoking_arr[i]
        bmi_i = bmi_arr[i]
        egfr_i = egfr_arr[i]
        bptreat_i = bptreat_arr[i]
        statin_i = statin_arr[i]
        uacr_i = uacr_arr[i]

        age_std = (age_i - 55) / 10
        age_std_sq = age_std**2
        nonhdl_cvd = mmol_conversion(tc_i - hdl_i) - 3.5
        nonhdl_ascvd = mmol_conversion(tc_i) - mmol_conversion(hdl_i) - 3.5
        hdl_std = (mmol_conversion(hdl_i) - 1.3) / 0.3
        sbp_low = (min(sbp_i, 110) - 110) / 20
        sbp_high = (max(sbp_i, 110) - 130) / 20
        egfr_low = (min(egfr_i, 60) - 60) / (-15)
        egfr_high = (max(egfr_i, 60) - 90) / (-15)
        bmi_low = (min(bmi_i, 30) - 25) / 5
        bmi_high = (max(bmi_i, 30) - 30) / 5

        uacr_adj = adjust_uacr(np.array([uacr_i]))[0]
        uacr_term: float = np.log(uacr_adj) if not np.isnan(uacr_i) else np.nan  # type: ignore[assignment]

        result_i = _compute_uacr_outcomes(
            coeffs,
            age_std,
            age_std_sq,
            nonhdl_cvd,
            nonhdl_ascvd,
            hdl_std,
            sbp_low,
            sbp_high,
            dm_i,
            smoking_i,
            bmi_low,
            bmi_high,
            egfr_low,
            egfr_high,
            bptreat_i,
            statin_i,
            uacr_term,
        )

        for key, value in result_i.items():
            results[key][i] = value

    results_df = pd.DataFrame(results)
    results_df = mask_invalid_uacr(
        results_df,
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        bmi_arr,
        uacr_arr,
    )
    return results_df


def _compute_uacr_outcomes(
    coeffs: Dict,
    age_std: float,
    age_std_sq: float,
    nonhdl_cvd: float,
    nonhdl_ascvd: float,
    hdl_std: float,
    sbp_low: float,
    sbp_high: float,
    dm: float,
    smoking: float,
    bmi_low: float,
    bmi_high: float,
    egfr_low: float,
    egfr_high: float,
    bptreat: float,
    statin: float,
    uacr_term: float,
) -> Dict[str, float]:
    """Compute all outcomes for uacr model."""
    result: Dict[str, float] = {}

    for outcome_key, nonhdl_std in [
        ("10yr_CVD", nonhdl_cvd),
        ("10yr_ASCVD", nonhdl_ascvd),
        ("30yr_CVD", nonhdl_cvd),
        ("30yr_ASCVD", nonhdl_ascvd),
    ]:
        for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
            c = coeffs.get(f"{prefix}_{outcome_key.split('_')[1]}", {})
            logor = c.get("intercept", 0.0)
            logor += c.get("age", 0) * age_std
            logor += c.get("nonhdl", 0) * nonhdl_std
            logor += c.get("hdl", 0) * hdl_std
            logor += c.get("sbp_low", 0) * sbp_low
            logor += c.get("sbp_high", 0) * sbp_high
            logor += c.get("dm", 0) * dm
            logor += c.get("smoking", 0) * smoking
            logor += c.get("egfr_low", 0) * egfr_low
            logor += c.get("egfr_high", 0) * egfr_high
            logor += c.get("bptreat", 0) * bptreat
            logor += c.get("statin", 0) * statin
            logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
            logor += c.get("statin_nonhdl", 0) * statin * nonhdl_std
            logor += c.get("age_nonhdl", 0) * age_std * nonhdl_std
            logor += c.get("age_hdl", 0) * age_std * hdl_std
            logor += c.get("age_sbp", 0) * age_std * sbp_high
            logor += c.get("age_dm", 0) * age_std * dm
            logor += c.get("age_smoking", 0) * age_std * smoking
            logor += c.get("age_egfr", 0) * age_std * egfr_low
            if has_age_sq:
                logor += c.get("age_sq", 0) * age_std_sq

            if uacr_term is not None and not np.isnan(uacr_term):
                logor += c.get("uacr", 0) * uacr_term
            else:
                logor += c.get("uacr_missing", 0)

            result[f"prevent_uacr_{prefix}_{outcome_key.split('_')[1]}"] = (
                logor_to_risk(np.array([logor]))[0]
            )

    for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
        c = coeffs.get(f"{prefix}_HF", {})
        logor = c.get("intercept", 0.0)
        logor += c.get("age", 0) * age_std
        logor += c.get("sbp_low", 0) * sbp_low
        logor += c.get("sbp_high", 0) * sbp_high
        logor += c.get("dm", 0) * dm
        logor += c.get("smoking", 0) * smoking
        logor += c.get("bmi_low", 0) * bmi_low
        logor += c.get("bmi_high", 0) * bmi_high
        logor += c.get("egfr_low", 0) * egfr_low
        logor += c.get("egfr_high", 0) * egfr_high
        logor += c.get("bptreat", 0) * bptreat
        logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
        logor += c.get("age_sbp", 0) * age_std * sbp_high
        logor += c.get("age_dm", 0) * age_std * dm
        logor += c.get("age_smoking", 0) * age_std * smoking
        logor += c.get("age_bmi", 0) * age_std * bmi_high
        logor += c.get("age_egfr", 0) * age_std * egfr_low
        if has_age_sq:
            logor += c.get("age_sq", 0) * age_std_sq

        if uacr_term is not None and not np.isnan(uacr_term):
            logor += c.get("uacr", 0) * uacr_term
        else:
            logor += c.get("uacr_missing", 0)

        result[f"prevent_uacr_{prefix}_HF"] = logor_to_risk(np.array([logor]))[0]

    return result


def prevent_hba1c(
    sex: ArrayLike,
    age: ArrayLike,
    tc: ArrayLike,
    hdl: ArrayLike,
    sbp: ArrayLike,
    dm: ArrayLike,
    smoking: ArrayLike,
    bmi: ArrayLike,
    egfr: ArrayLike,
    bptreat: ArrayLike,
    statin: ArrayLike,
    hba1c: ArrayLike,
) -> pd.DataFrame:
    """Model with HbA1c add-on."""
    inputs = _prepare_inputs(
        sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, hba1c
    )
    (
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        bmi_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        hba1c_arr,
    ) = inputs

    results: Dict[str, np.ndarray] = {
        "prevent_hba1c_10yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_hba1c_10yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_hba1c_10yr_HF": np.full(len(sex_arr), np.nan),
        "prevent_hba1c_30yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_hba1c_30yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_hba1c_30yr_HF": np.full(len(sex_arr), np.nan),
    }

    for i in range(len(sex_arr)):
        sex_i = int(sex_arr[i])
        if np.isnan(sex_i) or sex_i not in [0, 1]:
            continue

        coeffs = get_coefficients("hba1c", sex_i)

        age_i = age_arr[i]
        tc_i = tc_arr[i]
        hdl_i = hdl_arr[i]
        sbp_i = sbp_arr[i]
        dm_i = dm_arr[i]
        smoking_i = smoking_arr[i]
        bmi_i = bmi_arr[i]
        egfr_i = egfr_arr[i]
        bptreat_i = bptreat_arr[i]
        statin_i = statin_arr[i]
        hba1c_i = hba1c_arr[i]

        age_std = (age_i - 55) / 10
        age_std_sq = age_std**2
        nonhdl_cvd = mmol_conversion(tc_i - hdl_i) - 3.5
        nonhdl_ascvd = mmol_conversion(tc_i) - mmol_conversion(hdl_i) - 3.5
        hdl_std = (mmol_conversion(hdl_i) - 1.3) / 0.3
        sbp_low = (min(sbp_i, 110) - 110) / 20
        sbp_high = (max(sbp_i, 110) - 130) / 20
        egfr_low = (min(egfr_i, 60) - 60) / (-15)
        egfr_high = (max(egfr_i, 60) - 90) / (-15)
        bmi_low = (min(bmi_i, 30) - 25) / 5
        bmi_high = (max(bmi_i, 30) - 30) / 5

        hba1c_dm = (hba1c_i - 5.3) * dm_i if not np.isnan(hba1c_i) else np.nan
        hba1c_nodm = (hba1c_i - 5.3) * (1 - dm_i) if not np.isnan(hba1c_i) else np.nan
        hba1c_term: Tuple[float, float] = (
            (hba1c_dm, hba1c_nodm) if not np.isnan(hba1c_i) else (np.nan, np.nan)
        )  # type: ignore[assignment]

        result_i = _compute_hba1c_outcomes(
            coeffs,
            age_std,
            age_std_sq,
            nonhdl_cvd,
            nonhdl_ascvd,
            hdl_std,
            sbp_low,
            sbp_high,
            dm_i,
            smoking_i,
            bmi_low,
            bmi_high,
            egfr_low,
            egfr_high,
            bptreat_i,
            statin_i,
            hba1c_term,
        )

        for key, value in result_i.items():
            results[key][i] = value

    results_df = pd.DataFrame(results)
    results_df = mask_invalid_hba1c(
        results_df,
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        bmi_arr,
        hba1c_arr,
    )
    return results_df


def _compute_hba1c_outcomes(
    coeffs: Dict,
    age_std: float,
    age_std_sq: float,
    nonhdl_cvd: float,
    nonhdl_ascvd: float,
    hdl_std: float,
    sbp_low: float,
    sbp_high: float,
    dm: float,
    smoking: float,
    bmi_low: float,
    bmi_high: float,
    egfr_low: float,
    egfr_high: float,
    bptreat: float,
    statin: float,
    hba1c_term: Tuple[float, float],
) -> Dict[str, float]:
    """Compute all outcomes for hba1c model."""
    result: Dict[str, float] = {}

    for outcome_key, nonhdl_std in [
        ("10yr_CVD", nonhdl_cvd),
        ("10yr_ASCVD", nonhdl_ascvd),
        ("30yr_CVD", nonhdl_cvd),
        ("30yr_ASCVD", nonhdl_ascvd),
    ]:
        for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
            c = coeffs.get(f"{prefix}_{outcome_key.split('_')[1]}", {})
            logor = c.get("intercept", 0.0)
            logor += c.get("age", 0) * age_std
            logor += c.get("nonhdl", 0) * nonhdl_std
            logor += c.get("hdl", 0) * hdl_std
            logor += c.get("sbp_low", 0) * sbp_low
            logor += c.get("sbp_high", 0) * sbp_high
            logor += c.get("dm", 0) * dm
            logor += c.get("smoking", 0) * smoking
            logor += c.get("egfr_low", 0) * egfr_low
            logor += c.get("egfr_high", 0) * egfr_high
            logor += c.get("bptreat", 0) * bptreat
            logor += c.get("statin", 0) * statin
            logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
            logor += c.get("statin_nonhdl", 0) * statin * nonhdl_std
            logor += c.get("age_nonhdl", 0) * age_std * nonhdl_std
            logor += c.get("age_hdl", 0) * age_std * hdl_std
            logor += c.get("age_sbp", 0) * age_std * sbp_high
            logor += c.get("age_dm", 0) * age_std * dm
            logor += c.get("age_smoking", 0) * age_std * smoking
            logor += c.get("age_egfr", 0) * age_std * egfr_low
            if has_age_sq:
                logor += c.get("age_sq", 0) * age_std_sq

            if hba1c_term[0] is not None and not np.isnan(hba1c_term[0]):
                logor += c.get("hba1c_dm", 0) * hba1c_term[0]
                logor += c.get("hba1c_nodm", 0) * hba1c_term[1]
            else:
                logor += c.get("hba1c_missing", 0)

            result[f"prevent_hba1c_{prefix}_{outcome_key.split('_')[1]}"] = (
                logor_to_risk(np.array([logor]))[0]
            )

    for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
        c = coeffs.get(f"{prefix}_HF", {})
        logor = c.get("intercept", 0.0)
        logor += c.get("age", 0) * age_std
        logor += c.get("sbp_low", 0) * sbp_low
        logor += c.get("sbp_high", 0) * sbp_high
        logor += c.get("dm", 0) * dm
        logor += c.get("smoking", 0) * smoking
        logor += c.get("bmi_low", 0) * bmi_low
        logor += c.get("bmi_high", 0) * bmi_high
        logor += c.get("egfr_low", 0) * egfr_low
        logor += c.get("egfr_high", 0) * egfr_high
        logor += c.get("bptreat", 0) * bptreat
        logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
        logor += c.get("age_sbp", 0) * age_std * sbp_high
        logor += c.get("age_dm", 0) * age_std * dm
        logor += c.get("age_smoking", 0) * age_std * smoking
        logor += c.get("age_bmi", 0) * age_std * bmi_high
        logor += c.get("age_egfr", 0) * age_std * egfr_low
        if has_age_sq:
            logor += c.get("age_sq", 0) * age_std_sq

        if hba1c_term[0] is not None and not np.isnan(hba1c_term[0]):
            logor += c.get("hba1c_dm", 0) * hba1c_term[0]
            logor += c.get("hba1c_nodm", 0) * hba1c_term[1]
        else:
            logor += c.get("hba1c_missing", 0)

        result[f"prevent_hba1c_{prefix}_HF"] = logor_to_risk(np.array([logor]))[0]

    return result


def prevent_sdi(
    sex: ArrayLike,
    age: ArrayLike,
    tc: ArrayLike,
    hdl: ArrayLike,
    sbp: ArrayLike,
    dm: ArrayLike,
    smoking: ArrayLike,
    bmi: ArrayLike,
    egfr: ArrayLike,
    bptreat: ArrayLike,
    statin: ArrayLike,
    sdi: ArrayLike,
) -> pd.DataFrame:
    """Model with SDI add-on."""
    inputs = _prepare_inputs(
        sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, sdi
    )
    (
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        bmi_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        sdi_arr,
    ) = inputs

    results: Dict[str, np.ndarray] = {
        "prevent_sdi_10yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_sdi_10yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_sdi_10yr_HF": np.full(len(sex_arr), np.nan),
        "prevent_sdi_30yr_CVD": np.full(len(sex_arr), np.nan),
        "prevent_sdi_30yr_ASCVD": np.full(len(sex_arr), np.nan),
        "prevent_sdi_30yr_HF": np.full(len(sex_arr), np.nan),
    }

    for i in range(len(sex_arr)):
        sex_i = int(sex_arr[i])
        if np.isnan(sex_i) or sex_i not in [0, 1]:
            continue

        coeffs = get_coefficients("sdi", sex_i)

        age_i = age_arr[i]
        tc_i = tc_arr[i]
        hdl_i = hdl_arr[i]
        sbp_i = sbp_arr[i]
        dm_i = dm_arr[i]
        smoking_i = smoking_arr[i]
        bmi_i = bmi_arr[i]
        egfr_i = egfr_arr[i]
        bptreat_i = bptreat_arr[i]
        statin_i = statin_arr[i]
        sdi_i = sdi_arr[i]

        age_std = (age_i - 55) / 10
        age_std_sq = age_std**2
        nonhdl_cvd = mmol_conversion(tc_i - hdl_i) - 3.5
        nonhdl_ascvd = mmol_conversion(tc_i) - mmol_conversion(hdl_i) - 3.5
        hdl_std = (mmol_conversion(hdl_i) - 1.3) / 0.3
        sbp_low = (min(sbp_i, 110) - 110) / 20
        sbp_high = (max(sbp_i, 110) - 130) / 20
        egfr_low = (min(egfr_i, 60) - 60) / (-15)
        egfr_high = (max(egfr_i, 60) - 90) / (-15)
        bmi_low = (min(bmi_i, 30) - 25) / 5
        bmi_high = (max(bmi_i, 30) - 30) / 5

        sdi_cat = sdicat(np.array([sdi_i]))[0]
        sdi_term1 = (2 - sdi_cat) * sdi_cat if not np.isnan(sdi_i) else np.nan
        sdi_term2 = (sdi_cat - 1) * (0.5 * sdi_cat) if not np.isnan(sdi_i) else np.nan
        sdi_term: Tuple[float, float] = (
            (sdi_term1, sdi_term2) if not np.isnan(sdi_i) else (np.nan, np.nan)
        )  # type: ignore[assignment]

        result_i = _compute_sdi_outcomes(
            coeffs,
            age_std,
            age_std_sq,
            nonhdl_cvd,
            nonhdl_ascvd,
            hdl_std,
            sbp_low,
            sbp_high,
            dm_i,
            smoking_i,
            bmi_low,
            bmi_high,
            egfr_low,
            egfr_high,
            bptreat_i,
            statin_i,
            sdi_term,
        )

        for key, value in result_i.items():
            results[key][i] = value

    results_df = pd.DataFrame(results)
    results_df = mask_invalid_sdi(
        results_df,
        sex_arr,
        age_arr,
        tc_arr,
        hdl_arr,
        sbp_arr,
        dm_arr,
        smoking_arr,
        egfr_arr,
        bptreat_arr,
        statin_arr,
        bmi_arr,
        sdi_arr,
    )
    return results_df


def _compute_sdi_outcomes(
    coeffs: Dict,
    age_std: float,
    age_std_sq: float,
    nonhdl_cvd: float,
    nonhdl_ascvd: float,
    hdl_std: float,
    sbp_low: float,
    sbp_high: float,
    dm: float,
    smoking: float,
    bmi_low: float,
    bmi_high: float,
    egfr_low: float,
    egfr_high: float,
    bptreat: float,
    statin: float,
    sdi_term: Tuple[float, float],
) -> Dict[str, float]:
    """Compute all outcomes for sdi model."""
    result: Dict[str, float] = {}

    for outcome_key, nonhdl_std in [
        ("10yr_CVD", nonhdl_cvd),
        ("10yr_ASCVD", nonhdl_ascvd),
        ("30yr_CVD", nonhdl_cvd),
        ("30yr_ASCVD", nonhdl_ascvd),
    ]:
        for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
            c = coeffs.get(f"{prefix}_{outcome_key.split('_')[1]}", {})
            logor = c.get("intercept", 0.0)
            logor += c.get("age", 0) * age_std
            logor += c.get("nonhdl", 0) * nonhdl_std
            logor += c.get("hdl", 0) * hdl_std
            logor += c.get("sbp_low", 0) * sbp_low
            logor += c.get("sbp_high", 0) * sbp_high
            logor += c.get("dm", 0) * dm
            logor += c.get("smoking", 0) * smoking
            logor += c.get("egfr_low", 0) * egfr_low
            logor += c.get("egfr_high", 0) * egfr_high
            logor += c.get("bptreat", 0) * bptreat
            logor += c.get("statin", 0) * statin
            logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
            logor += c.get("statin_nonhdl", 0) * statin * nonhdl_std
            logor += c.get("age_nonhdl", 0) * age_std * nonhdl_std
            logor += c.get("age_hdl", 0) * age_std * hdl_std
            logor += c.get("age_sbp", 0) * age_std * sbp_high
            logor += c.get("age_dm", 0) * age_std * dm
            logor += c.get("age_smoking", 0) * age_std * smoking
            logor += c.get("age_egfr", 0) * age_std * egfr_low
            if has_age_sq:
                logor += c.get("age_sq", 0) * age_std_sq

            if sdi_term[0] is not None and not np.isnan(sdi_term[0]):
                logor += c.get("sdi_term1", 0) * sdi_term[0]
                logor += c.get("sdi_term2", 0) * sdi_term[1]
            else:
                logor += c.get("sdi_missing", 0)

            result[f"prevent_sdi_{prefix}_{outcome_key.split('_')[1]}"] = logor_to_risk(
                np.array([logor])
            )[0]

    for prefix, has_age_sq in [("10yr", False), ("30yr", True)]:
        c = coeffs.get(f"{prefix}_HF", {})
        logor = c.get("intercept", 0.0)
        logor += c.get("age", 0) * age_std
        logor += c.get("sbp_low", 0) * sbp_low
        logor += c.get("sbp_high", 0) * sbp_high
        logor += c.get("dm", 0) * dm
        logor += c.get("smoking", 0) * smoking
        logor += c.get("bmi_low", 0) * bmi_low
        logor += c.get("bmi_high", 0) * bmi_high
        logor += c.get("egfr_low", 0) * egfr_low
        logor += c.get("egfr_high", 0) * egfr_high
        logor += c.get("bptreat", 0) * bptreat
        logor += c.get("bptreat_sbp", 0) * bptreat * sbp_high
        logor += c.get("age_sbp", 0) * age_std * sbp_high
        logor += c.get("age_dm", 0) * age_std * dm
        logor += c.get("age_smoking", 0) * age_std * smoking
        logor += c.get("age_bmi", 0) * age_std * bmi_high
        logor += c.get("age_egfr", 0) * age_std * egfr_low
        if has_age_sq:
            logor += c.get("age_sq", 0) * age_std_sq

        if sdi_term[0] is not None and not np.isnan(sdi_term[0]):
            logor += c.get("sdi_term1", 0) * sdi_term[0]
            logor += c.get("sdi_term2", 0) * sdi_term[1]
        else:
            logor += c.get("sdi_missing", 0)

        result[f"prevent_sdi_{prefix}_HF"] = logor_to_risk(np.array([logor]))[0]

    return result
