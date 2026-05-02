"""Standardized term computation for AHA PREVENT equations.

Transforms raw patient inputs into the standardized predictor terms used by
the equation coefficients (per spec 01 section 4.2).

All functions are vectorized: inputs and outputs are numpy arrays of length N.
NaN propagation is handled by the caller via validation masking; this module
simply performs arithmetic.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from pyahaprevent.helpers import adjust_uacr, mmol_conversion, sdicat

TermDict = Dict[str, np.ndarray]


def _as_float_array(value) -> np.ndarray:
    """Coerce any scalar / list / ndarray to a 1-D float64 ndarray."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def build_terms(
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
) -> TermDict:
    """Build the full set of standardized predictor terms for N patients.

    Returns a dict whose values are numpy arrays of length N. Keys include all
    terms that appear anywhere across the 5 models; callers reference only the
    subset they need.

    NaN inputs propagate naturally through arithmetic. The validation module
    is responsible for masking invalid outputs afterwards.
    """
    age = _as_float_array(age)
    tc = _as_float_array(tc)
    hdl = _as_float_array(hdl)
    sbp = _as_float_array(sbp)
    dm = _as_float_array(dm)
    smoking = _as_float_array(smoking)
    bmi = _as_float_array(bmi)
    egfr = _as_float_array(egfr)
    bptreat = _as_float_array(bptreat)
    statin = _as_float_array(statin)

    age_std = (age - 55.0) / 10.0
    age_std_sq = age_std**2

    # Non-HDL cholesterol comes in two forms (spec 01 §4.2):
    #   nonhdl_cvd:   mmol_conversion(tc - hdl) - 3.5
    #     (used by base model CVD outcomes)
    #   nonhdl_ascvd: mmol_conversion(tc) - mmol_conversion(hdl) - 3.5
    # These are mathematically identical (mmol_conversion is linear), but we
    # preserve both forms to match the R source exactly.
    nonhdl_cvd = mmol_conversion(tc - hdl) - 3.5
    nonhdl_ascvd = mmol_conversion(tc) - mmol_conversion(hdl) - 3.5

    hdl_std = (mmol_conversion(hdl) - 1.3) / 0.3

    sbp_low = (np.minimum(sbp, 110.0) - 110.0) / 20.0
    sbp_high = (np.maximum(sbp, 110.0) - 130.0) / 20.0

    egfr_low = (np.minimum(egfr, 60.0) - 60.0) / (-15.0)
    egfr_high = (np.maximum(egfr, 60.0) - 90.0) / (-15.0)

    bmi_low = (np.minimum(bmi, 30.0) - 25.0) / 5.0
    bmi_high = (np.maximum(bmi, 30.0) - 30.0) / 5.0

    terms: TermDict = {
        "sex": _as_float_array(sex),
        "age_std": age_std,
        "age_std_sq": age_std_sq,
        "nonhdl_cvd": nonhdl_cvd,
        "nonhdl_ascvd": nonhdl_ascvd,
        "hdl_std": hdl_std,
        "sbp_low": sbp_low,
        "sbp_high": sbp_high,
        "egfr_low": egfr_low,
        "egfr_high": egfr_high,
        "bmi_low": bmi_low,
        "bmi_high": bmi_high,
        "dm": dm,
        "smoking": smoking,
        "bptreat": bptreat,
        "statin": statin,
    }

    n = age_std.shape[0]

    if uacr is not None:
        uacr_arr = _as_float_array(uacr)
        # log(adjust(uacr)); NaN where uacr is NaN so core can branch.
        with np.errstate(invalid="ignore", divide="ignore"):
            terms["log_uacr"] = np.log(adjust_uacr(uacr_arr))
        terms["uacr_is_nan"] = np.isnan(uacr_arr)
    else:
        terms["log_uacr"] = np.full(n, np.nan)
        terms["uacr_is_nan"] = np.ones(n, dtype=bool)

    if hba1c is not None:
        hba1c_arr = _as_float_array(hba1c)
        terms["hba1c_dm"] = (hba1c_arr - 5.3) * dm
        terms["hba1c_nodm"] = (hba1c_arr - 5.3) * (1.0 - dm)
        terms["hba1c_is_nan"] = np.isnan(hba1c_arr)
    else:
        terms["hba1c_dm"] = np.full(n, np.nan)
        terms["hba1c_nodm"] = np.full(n, np.nan)
        terms["hba1c_is_nan"] = np.ones(n, dtype=bool)

    if sdi is not None:
        sdi_arr = _as_float_array(sdi)
        t = sdicat(sdi_arr)
        terms["sdi_t1"] = (2.0 - t) * t
        terms["sdi_t2"] = (t - 1.0) * (0.5 * t)
        terms["sdi_is_nan"] = np.isnan(sdi_arr)
    else:
        terms["sdi_t1"] = np.full(n, np.nan)
        terms["sdi_t2"] = np.full(n, np.nan)
        terms["sdi_is_nan"] = np.ones(n, dtype=bool)

    return terms
