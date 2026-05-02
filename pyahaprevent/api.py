"""Public API for AHA PREVENT cardiovascular risk equations.

Ten functions, two per model (per spec 02):

- ``*_single(...)``: scalar keyword inputs -> ``Dict[str, float]``.
- ``*_batch(df)``:   ``pandas.DataFrame`` input -> ``pandas.DataFrame``.

All computation is delegated to the vectorized pipeline in ``_pipeline.py``;
this module holds only the 10 public wrappers with explicit signatures so
call-sites get named-argument checking and IDE auto-completion. Per-function
docstrings are assembled in ``_docs.py`` and attached below.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from pyahaprevent._docs import BATCH_DOCS, SINGLE_DOCS
from pyahaprevent._pipeline import run_batch, run_single

# ---------- Base model ----------


def prevent_base_single(
    sex: float,
    age: float,
    tc: float,
    hdl: float,
    sbp: float,
    dm: float,
    smoking: float,
    bmi: float,
    egfr: float,
    bptreat: float,
    statin: float,
) -> Dict[str, float]:
    return run_single("base", locals())


def prevent_base_batch(df: pd.DataFrame) -> pd.DataFrame:
    return run_batch("base", df)


# ---------- UACR model ----------


def prevent_uacr_single(
    sex: float,
    age: float,
    tc: float,
    hdl: float,
    sbp: float,
    dm: float,
    smoking: float,
    bmi: float,
    egfr: float,
    bptreat: float,
    statin: float,
    uacr: float,
) -> Dict[str, float]:
    return run_single("uacr", locals())


def prevent_uacr_batch(df: pd.DataFrame) -> pd.DataFrame:
    return run_batch("uacr", df)


# ---------- HbA1c model ----------


def prevent_hba1c_single(
    sex: float,
    age: float,
    tc: float,
    hdl: float,
    sbp: float,
    dm: float,
    smoking: float,
    bmi: float,
    egfr: float,
    bptreat: float,
    statin: float,
    hba1c: float,
) -> Dict[str, float]:
    return run_single("hba1c", locals())


def prevent_hba1c_batch(df: pd.DataFrame) -> pd.DataFrame:
    return run_batch("hba1c", df)


# ---------- SDI model ----------


def prevent_sdi_single(
    sex: float,
    age: float,
    tc: float,
    hdl: float,
    sbp: float,
    dm: float,
    smoking: float,
    bmi: float,
    egfr: float,
    bptreat: float,
    statin: float,
    sdi: float,
) -> Dict[str, float]:
    return run_single("sdi", locals())


def prevent_sdi_batch(df: pd.DataFrame) -> pd.DataFrame:
    return run_batch("sdi", df)


# ---------- Full model ----------


def prevent_full_single(
    sex: float,
    age: float,
    tc: float,
    hdl: float,
    sbp: float,
    dm: float,
    smoking: float,
    bmi: float,
    egfr: float,
    bptreat: float,
    statin: float,
    uacr: float,
    hba1c: float,
    sdi: float,
) -> Dict[str, float]:
    return run_single("full", locals())


def prevent_full_batch(df: pd.DataFrame) -> pd.DataFrame:
    return run_batch("full", df)


# Attach the numpy-style docstrings assembled in _docs.py.
_SINGLE_FUNCS = {
    "base": prevent_base_single,
    "uacr": prevent_uacr_single,
    "hba1c": prevent_hba1c_single,
    "sdi": prevent_sdi_single,
    "full": prevent_full_single,
}
_BATCH_FUNCS = {
    "base": prevent_base_batch,
    "uacr": prevent_uacr_batch,
    "hba1c": prevent_hba1c_batch,
    "sdi": prevent_sdi_batch,
    "full": prevent_full_batch,
}
for _model, _fn in _SINGLE_FUNCS.items():
    _fn.__doc__ = SINGLE_DOCS[_model]
for _model, _fn in _BATCH_FUNCS.items():
    _fn.__doc__ = BATCH_DOCS[_model]
