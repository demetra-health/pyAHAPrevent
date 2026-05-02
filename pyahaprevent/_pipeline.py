"""Internal shared pipeline for AHA PREVENT public API functions.

Exposes _single and _batch helpers, plus model/column registries. Used by
api.py to implement the 10 public functions without duplicating logic.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from pyahaprevent.core import compute_risks
from pyahaprevent.terms import build_terms
from pyahaprevent.validation import apply_masks

_BASE_COLUMNS: Tuple[str, ...] = (
    "sex",
    "age",
    "tc",
    "hdl",
    "sbp",
    "dm",
    "smoking",
    "bmi",
    "egfr",
    "bptreat",
    "statin",
)

MODEL_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "base": _BASE_COLUMNS,
    "uacr": _BASE_COLUMNS + ("uacr",),
    "hba1c": _BASE_COLUMNS + ("hba1c",),
    "sdi": _BASE_COLUMNS + ("sdi",),
    "full": _BASE_COLUMNS + ("uacr", "hba1c", "sdi"),
}

_ADDON_COLUMNS = ("uacr", "hba1c", "sdi")


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _to_float_array(value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def _run(model: str, inputs: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Shared pipeline: build terms -> compute risks -> mask -> rename columns."""
    term_kwargs = {k: inputs[k] for k in _BASE_COLUMNS}
    for addon in _ADDON_COLUMNS:
        if addon in inputs:
            term_kwargs[addon] = inputs[addon]

    terms = build_terms(**term_kwargs)
    df = compute_risks(model, terms)

    mask_kwargs = {k: inputs[k] for k in _BASE_COLUMNS}
    for addon in _ADDON_COLUMNS:
        mask_kwargs[addon] = inputs.get(addon)
    df = apply_masks(df, **mask_kwargs)

    df.columns = [f"prevent_{model}_{c}" for c in df.columns]
    return df


def run_single(model: str, values: Dict[str, float]) -> Dict[str, float]:
    """Run the shared pipeline for a single patient given as a dict of scalars."""
    cols = MODEL_COLUMNS[model]
    inputs = {k: _to_float_array(values[k]) for k in cols}
    return _run(model, inputs).iloc[0].to_dict()


def run_batch(model: str, df: pd.DataFrame) -> pd.DataFrame:
    """Run the shared pipeline for a batch DataFrame (validates required columns)."""
    cols = MODEL_COLUMNS[model]
    _validate_columns(df, cols)
    inputs = {c: _to_float_array(df[c].to_numpy()) for c in cols}
    return _run(model, inputs)
