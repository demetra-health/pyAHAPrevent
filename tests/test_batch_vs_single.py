"""Property test: single-patient calls must match per-row batch results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyahaprevent import (
    prevent_base_batch,
    prevent_base_single,
    prevent_full_batch,
    prevent_full_single,
    prevent_hba1c_batch,
    prevent_hba1c_single,
    prevent_sdi_batch,
    prevent_sdi_single,
    prevent_uacr_batch,
    prevent_uacr_single,
)

_MODEL_PAIRS = {
    "base": (
        prevent_base_single,
        prevent_base_batch,
        (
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
        ),
    ),
    "uacr": (
        prevent_uacr_single,
        prevent_uacr_batch,
        (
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
        ),
    ),
    "hba1c": (
        prevent_hba1c_single,
        prevent_hba1c_batch,
        (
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
        ),
    ),
    "sdi": (
        prevent_sdi_single,
        prevent_sdi_batch,
        (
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
        ),
    ),
    "full": (
        prevent_full_single,
        prevent_full_batch,
        (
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
        ),
    ),
}


def _random_valid_patients(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sex": rng.integers(0, 2, n),
            "age": rng.integers(30, 80, n),
            "tc": rng.integers(130, 321, n),
            "hdl": rng.integers(20, 101, n),
            "sbp": rng.integers(90, 201, n),
            "dm": rng.integers(0, 2, n),
            "smoking": rng.integers(0, 2, n),
            "bmi": rng.uniform(18.5, 39.9, n),
            "egfr": rng.uniform(15.0, 120.0, n),
            "bptreat": rng.integers(0, 2, n),
            "statin": rng.integers(0, 2, n),
            "uacr": rng.uniform(0.1, 300.0, n),
            "hba1c": rng.uniform(4.0, 12.0, n),
            "sdi": rng.integers(1, 11, n),
        }
    )


@pytest.mark.parametrize("model", list(_MODEL_PAIRS.keys()))
def test_single_equals_batch(model):
    single_fn, batch_fn, cols = _MODEL_PAIRS[model]
    rng = np.random.default_rng(seed=42)
    df = _random_valid_patients(rng, n=20)[list(cols)]
    batch_result = batch_fn(df)
    for i in range(len(df)):
        single_result = single_fn(**df.iloc[i].to_dict())
        for col in batch_result.columns:
            b = batch_result[col].iloc[i]
            s = single_result[col]
            if pd.isna(b):
                assert pd.isna(s), f"{model}/{col} row {i}: batch=NaN, single={s}"
            else:
                assert b == s, f"{model}/{col} row {i}: batch={b}, single={s}"


@pytest.mark.parametrize("model", list(_MODEL_PAIRS.keys()))
def test_batch_empty_dataframe(model):
    """A batch call with zero rows should return a zero-row DataFrame with the
    correct 6 output columns, not raise or crash."""
    _, batch_fn, cols = _MODEL_PAIRS[model]
    empty_df = pd.DataFrame({c: pd.Series(dtype=float) for c in cols})
    result = batch_fn(empty_df)
    assert len(result) == 0
    assert list(result.columns) == [
        f"prevent_{model}_10yr_CVD",
        f"prevent_{model}_10yr_ASCVD",
        f"prevent_{model}_10yr_HF",
        f"prevent_{model}_30yr_CVD",
        f"prevent_{model}_30yr_ASCVD",
        f"prevent_{model}_30yr_HF",
    ]
