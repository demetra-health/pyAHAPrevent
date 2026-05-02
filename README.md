[![CI](https://github.com/demetra-health/pyAHAPrevent/actions/workflows/ci.yml/badge.svg)](https://github.com/demetra-health/pyAHAPrevent/actions/workflows/ci.yml)

# pyAHAPrevent

Python port of the AHA PREVENT cardiovascular risk equations.

## Description

This package provides Python implementations of the American Heart Association's PREVENT cardiovascular risk prediction equations. These equations predict 10-year and 30-year risks for Total CVD, ASCVD, and Heart Failure based on patient risk factors.

**Reference**: Khan et al. (2024) "Development and Validation of the American Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT) Equations." *Circulation*, 149(6), 430-449.

## Installation

```bash
pip install pyahaprevent
```

## Usage

```python
from pyahaprevent import prevent_base, prevent_full, prevent_uacr, prevent_hba1c, prevent_sdi

# Base model (11 parameters)
result = prevent_base(
    sex=1,           # 0=male, 1=female
    age=45,          # years (30-79)
    tc=200,          # total cholesterol (mg/dL)
    hdl=60,          # HDL cholesterol (mg/dL)
    sbp=120,         # systolic BP (mmHg)
    dm=1,            # diabetes (0=no, 1=yes)
    smoking=0,       # smoking (0=no, 1=yes)
    bmi=25,          # BMI (kg/m2)
    egfr=95,         # eGFR (mL/min/1.73m2)
    bptreat=0,       # BP treatment (0=no, 1=yes)
    statin=0         # statin use (0=no, 1=yes)
)
print(result)
```

### Available Functions

| Function | Description | Parameters |
|----------|-------------|------------|
| `prevent_base()` | Base model | sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin |
| `prevent_full()` | Full model | + uacr, hba1c, sdi |
| `prevent_uacr()` | UACR model | + uacr |
| `prevent_hba1c()` | HbA1c model | + hba1c |
| `prevent_sdi()` | SDI model | + sdi |

### Output

All functions return a `pandas.DataFrame` with 6 columns:

| Column | Description |
|--------|-------------|
| `prevent_{model}_10yr_CVD` | 10-year Total CVD risk (%) |
| `prevent_{model}_10yr_ASCVD` | 10-year ASCVD risk (%) |
| `prevent_{model}_10yr_HF` | 10-year Heart Failure risk (%) |
| `prevent_{model}_30yr_CVD` | 30-year Total CVD risk (%) |
| `prevent_{model}_30yr_ASCVD` | 30-year ASCVD risk (%) |
| `prevent_{model}_30yr_HF` | 30-year Heart Failure risk (%) |

## Development

### Setup

```bash
git clone https://github.com/anomalyco/pyAHAPrevent.git
cd pyAHAPrevent
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest tests/
```

### Linting

```bash
ruff check pyahaprevent/
ruff format pyahaprevent/
```

## Project Structure

```
pyAHAPrevent/
├── pyahaprevent/
│   ├── __init__.py          # Package exports
│   ├── api.py               # Public API functions
│   ├── equations.py         # Core equation engine
│   ├── helpers.py           # Helper functions
│   └── coefficients/        # YAML coefficient files
│       ├── base_female.yaml
│       ├── base_male.yaml
│       ├── full_female.yaml
│       ├── full_male.yaml
│       ├── uacr_female.yaml
│       ├── uacr_male.yaml
│       ├── hba1c_female.yaml
│       ├── hba1c_male.yaml
│       ├── sdi_female.yaml
│       └── sdi_male.yaml
├── tests/
│   ├── test_helpers.py
│   ├── test_validation.py
│   ├── test_prevent_base.py
│   ├── test_prevent_full.py
│   ├── test_prevent_uacr.py
│   ├── test_prevent_hba1c.py
│   ├── test_prevent_sdi.py
│   └── test_vectorized.py
├── references/AHAprevent/   # R reference package
├── pyproject.toml
└── README.md
```

## License

GPL-3.0

## Author

pyAHAPrevent contributors
