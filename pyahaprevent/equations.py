"""Core equation engine for AHA PREVENT."""

import os
from typing import Dict

import numpy as np
import yaml

_coefficients: Dict[str, Dict] = {}


def load_coefficients() -> None:
    """Load all 10 YAML coefficient files from the coefficients/ directory."""
    global _coefficients
    _coefficients = {}
    module_dir = os.path.dirname(__file__)
    coefficients_dir = os.path.join(module_dir, "coefficients")

    for filename in os.listdir(coefficients_dir):
        if filename.endswith(".yaml"):
            filepath = os.path.join(coefficients_dir, filename)
            model_sex = filename.replace(".yaml", "")
            with open(filepath, "r") as f:
                _coefficients[model_sex] = yaml.safe_load(f)


def get_coefficients(model: str, sex: int) -> Dict:
    """Return coefficient dict for model and sex.

    Parameters
    ----------
    model : str
        Model name ('base', 'full', 'uacr', 'hba1c', or 'sdi')
    sex : int
        Sex (0 for male, 1 for female)

    Returns
    -------
    dict
        Coefficient dictionary for the specified model and sex

    """
    sex_label = "female" if sex == 1 else "male"
    key = f"{model}_{sex_label}"
    return _coefficients[key]


def logor_to_risk(logor: np.ndarray) -> np.ndarray:
    """Convert log-odds to risk percent.

    Parameters
    ----------
    logor : np.ndarray
        Log-odds values

    Returns
    -------
    np.ndarray
        Risk values in percent (0-100)

    """
    return 100.0 * np.exp(logor) / (1.0 + np.exp(logor))


load_coefficients()
