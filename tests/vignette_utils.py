"""Shared test helpers for loading vignette ground-truth CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

RTOL = 1e-4

_INPUT_COLUMNS_BY_MODEL: Dict[str, List[str]] = {
    "base": [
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
    ],
    "uacr": [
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
        "uacr",
    ],
    "hba1c": [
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
        "hba1c",
    ],
    "sdi": [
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
        "sdi",
    ],
    "full": [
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
        "uacr",
        "hba1c",
        "sdi",
    ],
}

_OUTPUT_COLUMNS = [
    "prevent_{m}_10yr_CVD",
    "prevent_{m}_10yr_ASCVD",
    "prevent_{m}_10yr_HF",
    "prevent_{m}_30yr_CVD",
    "prevent_{m}_30yr_ASCVD",
    "prevent_{m}_30yr_HF",
]


def load_vignette(model: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the vignette CSV for `model` and return (inputs_df, expected_df)."""
    df = pd.read_csv(DATA_DIR / f"vignette_{model}.csv")
    input_cols = _INPUT_COLUMNS_BY_MODEL[model]
    output_cols = [c.format(m=model) for c in _OUTPUT_COLUMNS]
    return df[input_cols].copy(), df[output_cols].copy()


def assert_series_close(actual: pd.Series, expected: pd.Series) -> None:
    """Assert two series are numerically close, treating NaN==NaN as equal."""
    assert list(actual.index) == list(expected.index), (
        f"Index mismatch: {list(actual.index)} vs {list(expected.index)}"
    )
    for col in actual.index:
        a, e = actual[col], expected[col]
        if pd.isna(e):
            assert pd.isna(a), f"{col}: expected NaN, got {a}"
        else:
            assert not pd.isna(a), f"{col}: expected {e}, got NaN"
            assert np.isclose(a, e, rtol=RTOL), f"{col}: expected {e}, got {a}"


def assert_frames_close(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Assert two DataFrames have equal shape + columns + close values."""
    assert actual.shape == expected.shape, (
        f"Shape mismatch: {actual.shape} vs {expected.shape}"
    )
    assert list(actual.columns) == list(expected.columns), (
        f"Column mismatch: {list(actual.columns)} vs {list(expected.columns)}"
    )
    for i in range(len(actual)):
        assert_series_close(actual.iloc[i], expected.iloc[i])
