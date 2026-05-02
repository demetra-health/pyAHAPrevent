[![CI](https://github.com/demetra-health/pyAHAPrevent/actions/workflows/ci.yml/badge.svg)](https://github.com/demetra-health/pyAHAPrevent/actions/workflows/ci.yml)

# pyAHAPrevent

Python port of the American Heart Association **PREVENT** cardiovascular
risk-prediction equations.

## Description

`pyahaprevent` implements the AHA PREVENT equations for 10-year and 30-year
risk of Total CVD, ASCVD, and Heart Failure. Five model variants are available:
`base`, `uacr`, `hba1c`, `sdi`, and `full` (base + all three optional
predictors).

The package is a line-for-line port of the reference R package shipped in
[`references/AHAprevent/`](references/AHAprevent/). Numerical outputs match
the R vignette to six decimal places.

**Reference**: Khan et al. (2024) *Development and Validation of the American
Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT)
Equations*. *Circulation*, 149(6), 430-449.

## Installation

```bash
pip install pyahaprevent
```

## Usage

The package exposes **ten** functions (two per model): a `*_single` variant
for a single patient and a `*_batch` variant for a DataFrame of patients.

### Single patient

```python
from pyahaprevent import prevent_base_single

result = prevent_base_single(
    sex=1,        # 0 = male, 1 = female
    age=45,       # years (30-79)
    tc=200,       # total cholesterol (mg/dL)
    hdl=60,       # HDL cholesterol (mg/dL)
    sbp=120,      # systolic BP (mmHg)
    dm=1,         # diabetes (0 / 1)
    smoking=0,    # current smoker (0 / 1)
    bmi=25,       # BMI (kg/m^2)
    egfr=95,      # eGFR (mL/min/1.73 m^2)
    bptreat=0,    # on BP treatment (0 / 1)
    statin=0,     # on statin therapy (0 / 1)
)
print(result)
# {'prevent_base_10yr_CVD': 3.379..., 'prevent_base_10yr_ASCVD': 2.101...,
#  'prevent_base_10yr_HF': 1.698..., 'prevent_base_30yr_CVD': 20.649...,
#  'prevent_base_30yr_ASCVD': 11.996..., 'prevent_base_30yr_HF': 12.794...}
```

### Batch processing

```python
import pandas as pd
from pyahaprevent import prevent_full_batch

df = pd.DataFrame({
    "sex":     [1, 0],
    "age":     [45, 55],
    "tc":      [200, 240],
    "hdl":     [60, 50],
    "sbp":     [120, 140],
    "dm":      [1, 0],
    "smoking": [0, 1],
    "bmi":     [25, 30],
    "egfr":    [95, 85],
    "bptreat": [0, 1],
    "statin":  [0, 1],
    "uacr":    [10, 20],
    "hba1c":   [5.5, 6.5],
    "sdi":     [5, 8],
})
risks = prevent_full_batch(df)
```

`_batch` raises `ValueError` if required columns are missing. It never raises
for out-of-range values: invalid or missing inputs produce `NaN` in specific
output cells per the rules in [`specs/03-rewrite-plan.md`](specs/03-rewrite-plan.md).

See [USAGE.md](USAGE.md) for full examples of every model variant.

## Available functions

| Model | Single | Batch | Extra parameters |
|-------|--------|-------|------------------|
| base  | `prevent_base_single`  | `prevent_base_batch`  | – |
| uacr  | `prevent_uacr_single`  | `prevent_uacr_batch`  | `uacr` |
| hba1c | `prevent_hba1c_single` | `prevent_hba1c_batch` | `hba1c` |
| sdi   | `prevent_sdi_single`   | `prevent_sdi_batch`   | `sdi` |
| full  | `prevent_full_single`  | `prevent_full_batch`  | `uacr`, `hba1c`, `sdi` |

All functions return six outcomes:

| Key / column | Meaning |
|--------------|---------|
| `prevent_{model}_10yr_CVD`   | 10-year total CVD risk (%) |
| `prevent_{model}_10yr_ASCVD` | 10-year ASCVD risk (%) |
| `prevent_{model}_10yr_HF`    | 10-year Heart Failure risk (%) |
| `prevent_{model}_30yr_CVD`   | 30-year total CVD risk (%) |
| `prevent_{model}_30yr_ASCVD` | 30-year ASCVD risk (%) |
| `prevent_{model}_30yr_HF`    | 30-year Heart Failure risk (%) |

## Project structure

```
pyAHAPrevent/
├── pyahaprevent/
│   ├── __init__.py         # re-exports 10 public functions
│   ├── api.py              # 10 public wrappers (prevent_*_single/batch)
│   ├── _pipeline.py        # shared pipeline: terms -> compute -> mask -> rename
│   ├── core.py             # vectorized compute_risks (log-odds -> risk%)
│   ├── terms.py            # standardized-term builder (age_std, nonhdl, ...)
│   ├── validation.py       # post-computation NaN masking (15 rules)
│   ├── coefficients.py     # YAML loader
│   ├── helpers.py          # mmol_conversion, adjust_uacr, sdicat
│   └── coefficients/       # 10 YAML files (5 models × 2 sexes)
├── tests/
│   ├── data/               # ground-truth CSVs from R vignette
│   └── test_*.py           # 76 tests incl. numerical assertions
├── specs/
│   ├── 01-aha-prevent-python-module.md   # math + coefficients
│   ├── 02-batch-api.md                   # public API shape
│   └── 03-rewrite-plan.md                # architecture + validation rules
├── references/AHAprevent/  # upstream R package (read-only reference)
├── pyproject.toml
├── USAGE.md                # full per-model usage guide
├── AGENTS.md               # agent-oriented guide to the codebase
└── README.md
```

## Development

```bash
git clone https://github.com/demetra-health/pyAHAPrevent.git
cd pyAHAPrevent
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

Run tests:

```bash
pytest tests/ -v
```

Lint / format:

```bash
ruff check pyahaprevent/ tests/
ruff format pyahaprevent/ tests/
```

## Correctness guarantees

- Every vignette example from the R package is asserted against our output
  with `rtol=1e-4` (see `tests/data/`).
- Every validation rule in spec 03 has at least one dedicated test.
- Batch and single-patient code paths produce bit-identical numerical results
  (property-tested on 20 random patients per model).

## License

GPL-3.0 (matches the upstream R package license).

## Authors

pyAHAPrevent contributors.
