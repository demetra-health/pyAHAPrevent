# Usage Guide

## Installation

```bash
pip install pyahaprevent
```

Or for development:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from pyahaprevent import prevent_base_single

# Calculate 10-year and 30-year cardiovascular risk for a single patient
result = prevent_base_single(
    sex=0,       # 0 = male, 1 = female
    age=50,      # years (30-79)
    tc=200,      # total cholesterol (mg/dL)
    hdl=50,      # HDL cholesterol (mg/dL)
    sbp=120,     # systolic blood pressure (mmHg)
    dm=0,        # diabetes status (0 = no, 1 = yes)
    smoking=0,   # smoking status (0 = no, 1 = yes)
    bmi=25,      # body mass index (kg/m²)
    egfr=90,     # estimated GFR (mL/min/1.73m²)
    bptreat=0,   # BP treatment (0 = no, 1 = yes)
    statin=0,    # statin use (0 = no, 1 = yes)
)

print(result)
```

Output:
```python
{
    'prevent_base_10yr_CVD': 2.7390,
    'prevent_base_10yr_ASCVD': 1.8536,
    'prevent_base_10yr_HF': 0.9864,
    'prevent_base_30yr_CVD': 17.7563,
    'prevent_base_30yr_ASCVD': 11.4541,
    'prevent_base_30yr_HF': 7.9355
}
```

## API Design

The package provides two entry points for each model:

- `*_single`: For single patient predictions, returns a `Dict[str, float]`
- `*_batch`: For batch processing from a DataFrame, returns a `pd.DataFrame`

```python
# Single patient - returns Dict
result = prevent_base_single(sex=0, age=50, tc=200, ...)

# Batch processing - returns DataFrame
import pandas as pd
df = pd.DataFrame({...})
result = prevent_base_batch(df)
```

## Batch Processing

For processing multiple patients, use the `*_batch` functions with a DataFrame:

```python
import pandas as pd
from pyahaprevent import prevent_base_batch

df = pd.DataFrame({
    'sex': [0, 1, 0],
    'age': [50, 55, 60],
    'tc': [200, 210, 220],
    'hdl': [50, 55, 45],
    'sbp': [120, 130, 125],
    'dm': [0, 1, 0],
    'smoking': [0, 1, 0],
    'bmi': [25, 30, 28],
    'egfr': [90, 85, 80],
    'bptreat': [0, 1, 0],
    'statin': [0, 0, 1],
})

result = prevent_base_batch(df)
print(result)
```

The batch functions validate that required columns are present and raise `ValueError` if any are missing.

## Output Format

All functions return 6 risk values:

| Key/Column | Description |
|------------|-------------|
| `{model}_10yr_CVD` | 10-year Total CVD risk (%) |
| `{model}_10yr_ASCVD` | 10-year ASCVD risk (%) |
| `{model}_10yr_HF` | 10-year Heart Failure risk (%) |
| `{model}_30yr_CVD` | 30-year Total CVD risk (%) |
| `{model}_30yr_ASCVD` | 30-year ASCVD risk (%) |
| `{model}_30yr_HF` | 30-year Heart Failure risk (%) |

## Model Variants

### Base Model (11 parameters)

```python
from pyahaprevent import prevent_base_single, prevent_base_batch

# Single patient
result = prevent_base_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=0
)

# Batch
df = pd.DataFrame({...})
result = prevent_base_batch(df)
```

### Full Model (14 parameters)

Includes UACR, HbA1c, and SDI:

```python
from pyahaprevent import prevent_full_single, prevent_full_batch

# Single patient
result = prevent_full_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=0,
    uacr=10,    # urine albumin-creatinine ratio (mg/g)
    hba1c=5.5,  # hemoglobin A1c (%)
    sdi=5       # Social Deprivation Index decile (1-10)
)

# Batch
df = pd.DataFrame({...})
result = prevent_full_batch(df)
```

### UACR Model (12 parameters)

```python
from pyahaprevent import prevent_uacr_single, prevent_uacr_batch

result = prevent_uacr_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=0,
    uacr=10  # urine albumin-creatinine ratio (mg/g)
)
```

### HbA1c Model (12 parameters)

```python
from pyahaprevent import prevent_hba1c_single, prevent_hba1c_batch

result = prevent_hba1c_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=0,
    hba1c=5.5  # hemoglobin A1c (%)
)
```

### SDI Model (12 parameters)

```python
from pyahaprevent import prevent_sdi_single, prevent_sdi_batch

result = prevent_sdi_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=0,
    sdi=5  # Social Deprivation Index decile (1-10)
)
```

## Missing Values

`numpy.nan` is treated as missing values:

```python
import numpy as np

# Missing HDL and statin - CVD/ASCVD will be NaN, HF will compute
result = prevent_base_single(
    sex=0, age=50, tc=200, hdl=np.nan, sbp=120,
    dm=0, smoking=0, bmi=25, egfr=90, bptreat=0, statin=np.nan
)

# Missing BMI - HF will be NaN, CVD/ASCVD will compute
result = prevent_base_single(
    sex=0, age=50, tc=200, hdl=50, sbp=120,
    dm=0, smoking=0, bmi=np.nan, egfr=90, bptreat=0, statin=0
)
```

For add-on models (UACR, HbA1c, SDI, Full), missing optional parameters use the "missing" coefficients per the spec.

## Parameter Reference

| Parameter | Type | Valid range | Description |
|-----------|------|-------------|-------------|
| `sex` | int | {0, 1} | Sex (0=male, 1=female) |
| `age` | int/float | [30, 79] | Age in years. Values in (59, 79] produce NaN for 30-year outputs. |
| `tc` | int/float | [130, 320] | Total cholesterol (mg/dL). Invalid masks CVD/ASCVD. |
| `hdl` | int/float | [20, 100] | HDL cholesterol (mg/dL). Invalid masks CVD/ASCVD. |
| `sbp` | int/float | [90, 200] | Systolic blood pressure (mmHg). |
| `dm` | int | {0, 1} | Diabetes status (0=no, 1=yes) |
| `smoking` | int | {0, 1} | Smoking status (0=no, 1=yes) |
| `bmi` | int/float | [18.5, 40) | Body mass index (kg/m²). Invalid masks HF. |
| `egfr` | int/float | > 0 | Estimated GFR (mL/min/1.73m²) |
| `bptreat` | int | {0, 1} | BP treatment (0=no, 1=yes) |
| `statin` | int | {0, 1} | Statin use (0=no, 1=yes). Invalid masks CVD/ASCVD. |
| `uacr` | int/float | ≥ 0, or NaN | Urine albumin-creatinine ratio (mg/g). NaN triggers missing-coefficient path. |
| `hba1c` | int/float | > 0, or NaN | Hemoglobin A1c (%). NaN triggers missing-coefficient path. |
| `sdi` | int | {1..10}, or NaN | Social Deprivation Index decile. NaN triggers missing-coefficient path. |

Out-of-range or otherwise invalid inputs never raise an exception; they
produce `NaN` in the affected output cells per the rules in
[`specs/03-rewrite-plan.md`](specs/03-rewrite-plan.md). The only exception
raised by this package is `ValueError` from `*_batch` when required
DataFrame columns are missing.

## Reference

Khan et al. (2024) "Development and Validation of the American Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT) Equations." *Circulation*, 149(6), 430-449.