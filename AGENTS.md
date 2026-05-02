# pyAHAPrevent - AGENTS.md

## Project Overview

Python port of the AHA PREVENT cardiovascular risk prediction equations from Khan et al. (2024). Implements 5 model variants for predicting 10-year and 30-year risks of Total CVD, ASCVD, and Heart Failure.

## Core Architecture

### Module Structure

- **`pyahaprevent/__init__.py`**: Package exports (imports 5 API functions)
- **`pyahaprevent/api.py`**: 5 public functions + 4 internal computation helpers
- **`pyahaprevent/equations.py`**: Coefficient loading + `logor_to_risk()` conversion
- **`pyahaprevent/helpers.py`**: 3 utility functions for data preprocessing
- **`pyahaprevent/coefficients/*.yaml`**: 10 YAML files (5 models × 2 sexes)

### Function Hierarchy

```
prevent_base()       # 11 parameters: sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin
├── prevent_uacr()   # + uacr (urine albumin-creatinine ratio)
├── prevent_hba1c()  # + hba1c (hemoglobin A1c)
├── prevent_sdi()    # + sdi (social deprivation index decile 1-10)
└── prevent_full()   # + uacr, hba1c, sdi (all 14 parameters)
```

### Output Format

All functions return `pd.DataFrame` with 6 columns:
- `{model}_10yr_CVD`, `{model}_10yr_ASCVD`, `{model}_10yr_HF`
- `{model}_30yr_CVD`, `{model}_30yr_ASCVD`, `{model}_30yr_HF`

## Key Implementation Details

### Input Processing (`api.py:21-33`)
- `_prepare_inputs()`: Broadcasts scalars to arrays, handles vectorization
- All parameters accept scalars or array-like values

### Risk Computation Flow

1. **Standardization** (per equation spec):
   - `age_std = (age - 55) / 10`
   - `age_std_sq = age_std²` (only for 30-year models)
   - Cholesterol: `0.02586 * mg/dL → mmol/L`
   - Non-HDL-CVD: `mmol(TC-HDL) - 3.5`
   - Non-HDL-ASCVD: `mmol(TC) - mmol(HDL) - 3.5`
   - HDL: `(mmol(HDL) - 1.3) / 0.3`
   - BP, eGFR, BMI: piecewise standardized (low/high thresholds)

2. **Log-Odds Calculation**:
   - Linear combination: `intercept + Σ(coeff × std_value)`
   - Includes interaction terms (age×non_hdl, age×hdl, age×sbp, etc.)
   - Add-on terms: `uacr`, `hba1c_dm/nodm`, `sdi_term1/term2`

3. **Risk Conversion** (`equations.py:48-62`):
   - `risk = 100 × exp(logOR) / (1 + exp(logOR))`

### Missing Value Handling

- **Base model**: Missing key inputs → NaN for relevant outcomes
  - Missing HDL/statin → NaN for CVD/ASCVD (not HF)
- **Add-on models**: Missing UACR/HbA1c/SDI → uses "missing" coefficients

## Coefficient Files

Located in `pyahaprevent/coefficients/`:

```
base_{male|female}.yaml
full_{male|female}.yaml
uacr_{male|female}.yaml
hba1c_{male|female}.yaml
sdi_{male|female}.yaml
```

Each YAML contains nested keys:
- `10yr_CVD`, `10yr_ASCVD`, `30yr_CVD`, `30yr_ASCVD`
- `10yr_HF`, `30yr_HF`

Each outcome has: `intercept` + predictor coefficients.

## Testing Strategy

### Test Files
- `tests/test_helpers.py`: Unit tests for 3 helper functions
- `tests/test_prevent_base.py`: Base model validation (spec examples)
- `tests/test_prevent_uacr.py`, `test_prevent_hba1c.py`, `test_prevent_sdi.py`
- `tests/test_prevent_full.py`: Full model integration
- `tests/test_vectorized.py`: Array input validation

### Test Coverage
- Single scalar inputs
- Vectorized array inputs
- Missing value scenarios (per spec sections 9.1-9.4)
- Helper function edge cases

## Development Commands

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint & format
ruff check pyahaprevent/
ruff format pyahaprevent/
```

## References

- **Primary**: Khan et al. (2024) "Development and Validation of the American Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT) Equations." *Circulation*, 149(6), 430-449.
- **R Reference**: `references/AHAprevent/` contains the original R implementation
