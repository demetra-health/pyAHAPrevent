"""Coefficient audit: parse R source, diff against YAML.

Marked with ``pytest.mark.audit`` so the default ``pytest tests/`` run
skips this slow, reference-heavy test. Run explicitly with::

    pytest tests/test_coefficient_audit.py -m audit -v
    pytest tests/ -m audit -v

CI invokes this via the manual ``audit`` workflow_dispatch job.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

# Make the scripts/ directory importable so the parser modules can be loaded.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from r_source_walker import extract_all  # noqa: E402

from pyahaprevent.coefficients import get_coefficients  # noqa: E402

pytestmark = pytest.mark.audit

_TOL = 1e-10


def _load_r_coefs_cached():
    # Parse the R source once per test session.
    if not hasattr(_load_r_coefs_cached, "_cache"):
        _load_r_coefs_cached._cache = extract_all()
    return _load_r_coefs_cached._cache


_MODELS = ("base", "uacr", "hba1c", "sdi", "full")
_SEX_LABELS = {0: "male", 1: "female"}
_OUTCOMES = (
    "10yr_CVD",
    "10yr_ASCVD",
    "10yr_HF",
    "30yr_CVD",
    "30yr_ASCVD",
    "30yr_HF",
)

_CASES = [
    (model, sex, outcome)
    for model in _MODELS
    for sex in (0, 1)
    for outcome in _OUTCOMES
]


@pytest.mark.parametrize("model,sex,outcome", _CASES)
def test_yaml_matches_r_source(model: str, sex: int, outcome: str) -> None:
    """Every YAML coefficient must equal the corresponding R source value."""
    r_coefs = _load_r_coefs_cached()
    key = f"{model}_{_SEX_LABELS[sex]}"
    r_terms = r_coefs[key][outcome]
    yaml_terms = get_coefficients(model, sex)[outcome]

    r_keys = set(r_terms)
    y_keys = set(yaml_terms)
    assert r_keys == y_keys, (
        f"{key}/{outcome} key set mismatch.\n"
        f"  Only in R:    {sorted(r_keys - y_keys)}\n"
        f"  Only in YAML: {sorted(y_keys - r_keys)}"
    )

    mismatches = [
        (k, r_terms[k], yaml_terms[k])
        for k in sorted(r_keys)
        if not math.isclose(r_terms[k], yaml_terms[k], abs_tol=_TOL)
    ]
    assert not mismatches, (
        f"{key}/{outcome} has {len(mismatches)} coefficient(s) differing from R:\n"
        + "\n".join(f"  {k}: R={r!r}  YAML={y!r}" for k, r, y in mismatches)
    )
