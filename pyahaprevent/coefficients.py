"""Coefficient loading for AHA PREVENT equations.

Loads YAML coefficient files (one per model/sex combination) at import time
and exposes a lookup function for retrieving outcome coefficients.
"""

from __future__ import annotations

import os
from typing import Dict

import yaml

_COEFFICIENTS: Dict[str, Dict] = {}
_MODELS = ("base", "full", "uacr", "hba1c", "sdi")
_SEX_LABELS = {0: "male", 1: "female"}


def _load_all() -> None:
    """Load all 10 YAML coefficient files from the coefficients/ directory."""
    _COEFFICIENTS.clear()
    module_dir = os.path.dirname(__file__)
    coefficients_dir = os.path.join(module_dir, "coefficients")

    for model in _MODELS:
        for sex_value, sex_label in _SEX_LABELS.items():
            filename = f"{model}_{sex_label}.yaml"
            filepath = os.path.join(coefficients_dir, filename)
            with open(filepath, "r", encoding="utf-8") as fh:
                _COEFFICIENTS[f"{model}_{sex_label}"] = yaml.safe_load(fh)


def get_coefficients(model: str, sex: int) -> Dict[str, Dict[str, float]]:
    """Return the coefficient dictionary for a given model and sex.

    Parameters
    ----------
    model : str
        Model name; one of 'base', 'full', 'uacr', 'hba1c', 'sdi'.
    sex : int
        Sex code: 0 = male, 1 = female.

    Returns
    -------
    dict
        Mapping from outcome name (e.g. '10yr_CVD', '30yr_HF') to a coefficient
        dictionary for that outcome.
    """
    if model not in _MODELS:
        raise ValueError(f"Unknown model '{model}'. Expected one of {_MODELS}.")
    if sex not in _SEX_LABELS:
        raise ValueError(f"Unknown sex code {sex}. Expected 0 (male) or 1 (female).")
    return _COEFFICIENTS[f"{model}_{_SEX_LABELS[sex]}"]


_load_all()
