# Spec 02: Batch API for AHA PREVENT

## Goal

Replace the existing API with clean, separate entry points for single-patient and batch use cases.

---

## Problem Statement

The current API (`prevent_base`, `prevent_full`, etc.) has inconsistent behavior:

- **Scalar inputs** (e.g., `age=50`): Returns DataFrame with 1 row - cumbersome for single-patient use
- **Array inputs** (e.g., `age=[50, 55]`): Returns DataFrame with N rows - works but not ideal for bulk data

Users typically want:
1. Simple API for single patient predictions (returns dict)
2. Efficient batch processing for multiple patients (DataFrame in, DataFrame out)

---

## Solution: Complete API Replacement

Replace the existing API with new function variants:

| Variant | Input | Output | Use Case |
|---------|-------|--------|----------|
| `_single` | Named parameters (scalars) | `Dict[str, float]` | Single patient prediction |
| `_batch` | `pd.DataFrame` with column names | `pd.DataFrame` | Batch processing |

**No backward compatibility** - Old functions are removed entirely.

---

## API Design

### Function Signatures

```python
from pyahaprevent import (
    prevent_base_single,
    prevent_base_batch,
    prevent_full_single,
    prevent_full_batch,
    prevent_uacr_single,
    prevent_uacr_batch,
    prevent_hba1c_single,
    prevent_hba1c_batch,
    prevent_sdi_single,
    prevent_sdi_batch,
)

# Single patient - returns dict
result = prevent_base_single(
    sex=0,      # int
    age=50,     # int
    tc=200,     # int
    hdl=50,     # int
    sbp=120,    # int
    dm=0,       # int
    smoking=0,  # int
    bmi=25,     # int
    egfr=90,    # int
    bptreat=0,  # int
    statin=0,   # int
)
# Returns: {'prevent_base_10yr_CVD': 2.74, 'prevent_base_10yr_ASCVD': 1.85, ...}

# Batch - returns DataFrame
patients_df = pd.DataFrame({
    'sex': [0, 1, 0],
    'age': [50, 55, 60],
    'tc': [200, 210, 220],
    'hdl': [50, 55, 60],
    'sbp': [120, 130, 140],
    'dm': [0, 1, 0],
    'smoking': [0, 0, 1],
    'bmi': [25, 30, 35],
    'egfr': [90, 80, 70],
    'bptreat': [0, 1, 1],
    'statin': [0, 0, 1],
})
result = prevent_base_batch(patients_df)
# Returns: DataFrame with 3 rows, 6 columns
```

### Return Types

| Function | Return Type | Example |
|----------|-------------|---------|
| `*_single` | `Dict[str, float]` | `{'prevent_base_10yr_CVD': 2.74, ...}` |
| `*_batch` | `pd.DataFrame` | DataFrame with N rows, 6 columns |

### Required Column Names for Batch Input

For batch functions, the input DataFrame **must** have these column names:

| Parameter | Column Name | Type | Required for Model |
|-----------|-------------|------|-------------------|
| sex | `sex` | int (0/1) | All |
| age | `age` | int/float | All |
| tc | `tc` | int/float | All |
| hdl | `hdl` | int/float | All |
| sbp | `sbp` | int/float | All |
| dm | `dm` | int (0/1) | All |
| smoking | `smoking` | int (0/1) | All |
| bmi | `bmi` | int/float | All |
| egfr | `egfr` | int/float | All |
| bptreat | `bptreat` | int (0/1) | All |
| statin | `statin` | int (0/1) | All |
| uacr | `uacr` | int/float | UACR, Full |
| hba1c | `hba1c` | int/float | HbA1c, Full |
| sdi | `sdi` | int (1-10) | SDI, Full |

### Output Column Names (Batch)

| Column Name | Description |
|-------------|-------------|
| `{model}_10yr_CVD` | 10-year Total CVD risk (%) |
| `{model}_10yr_ASCVD` | 10-year ASCVD risk (%) |
| `{model}_10yr_HF` | 10-year Heart Failure risk (%) |
| `{model}_30yr_CVD` | 30-year Total CVD risk (%) |
| `{model}_30yr_ASCVD` | 30-year ASCVD risk (%) |
| `{model}_30yr_HF` | 30-year Heart Failure risk (%) |

---

## Input Validation for Batch Functions

### Column Validation

Each batch function validates that required columns exist in the input DataFrame.

**Error on missing required columns:**
```python
def prevent_base_batch(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {'sex', 'age', 'tc', 'hdl', 'sbp', 'dm', 'smoking', 'bmi', 'egfr', 'bptreat', 'statin'}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    # ... rest of implementation
```

**Model-specific validation:**
- `prevent_base_batch`: Requires 11 columns (base model)
- `prevent_uacr_batch`: Requires 12 columns (base + uacr)
- `prevent_hba1c_batch`: Requires 12 columns (base + hba1c)
- `prevent_sdi_batch`: Requires 12 columns (base + sdi)
- `prevent_full_batch`: Requires 14 columns (all optional parameters)

### Optional Columns

For models with optional parameters (UACR, HbA1c, SDI, Full):
- If optional column is present: use value (or NaN if missing)
- If optional column is absent: use "missing" coefficients per spec

---

## Implementation Strategy

### Internal Implementation

The calculation logic resides in `_impl` functions. Both `*_single` and `*_batch` call the same implementation.

```python
def _prevent_base_impl(
    sex: np.ndarray,
    age: np.ndarray,
    tc: np.ndarray,
    hdl: np.ndarray,
    sbp: np.ndarray,
    dm: np.ndarray,
    smoking: np.ndarray,
    bmi: np.ndarray,
    egfr: np.ndarray,
    bptreat: np.ndarray,
    statin: np.ndarray,
) -> pd.DataFrame:
    """Internal implementation - vectorized computation."""
    # ... existing calculation logic ...
    return results_df


def prevent_base_single(
    sex: int,
    age: int,
    tc: int,
    hdl: int,
    sbp: int,
    dm: int,
    smoking: int,
    bmi: int,
    egfr: int,
    bptreat: int,
    statin: int,
) -> Dict[str, float]:
    """Single patient prediction."""
    result = _prevent_base_impl(
        np.array([sex]),
        np.array([age]),
        np.array([tc]),
        np.array([hdl]),
        np.array([sbp]),
        np.array([dm]),
        np.array([smoking]),
        np.array([bmi]),
        np.array([egfr]),
        np.array([bptreat]),
        np.array([statin]),
    )
    return result.iloc[0].to_dict()


def prevent_base_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Batch prediction from DataFrame."""
    required_columns = {'sex', 'age', 'tc', 'hdl', 'sbp', 'dm', 'smoking', 'bmi', 'egfr', 'bptreat', 'statin'}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return _prevent_base_impl(
        df['sex'].values,
        df['age'].values,
        df['tc'].values,
        df['hdl'].values,
        df['sbp'].values,
        df['dm'].values,
        df['smoking'].values,
        df['bmi'].values,
        df['egfr'].values,
        df['bptreat'].values,
        df['statin'].values,
    )
```

This ensures:
- Vectorized computation (no Python-level loop)
- Single source of truth for calculation logic
- Clean separation of concerns

---

## File Structure Changes

```
pyahaprevent/
  __init__.py              # Export new functions only
  api.py                   # Complete rewrite with _impl, _single, _batch variants
  equations.py            # Unchanged
  helpers.py              # Unchanged
  validation.py           # Unchanged
  coefficients/            # Unchanged
```

### Exports in `__init__.py`

```python
from pyahaprevent.api import (
    # Base model
    prevent_base_single,
    prevent_base_batch,
    # Full model
    prevent_full_single,
    prevent_full_batch,
    # UACR model
    prevent_uacr_single,
    prevent_uacr_batch,
    # HbA1c model
    prevent_hba1c_single,
    prevent_hba1c_batch,
    # SDI model
    prevent_sdi_single,
    prevent_sdi_batch,
)

__all__ = [
    "prevent_base_single",
    "prevent_base_batch",
    "prevent_full_single",
    "prevent_full_batch",
    "prevent_uacr_single",
    "prevent_uacr_batch",
    "prevent_hba1c_single",
    "prevent_hba1c_batch",
    "prevent_sdi_single",
    "prevent_sdi_batch",
]
```

---

## Testing

### Test Files to Update/Create

1. **test_prevent_base_single.py** - Tests for base_single
2. **test_prevent_base_batch.py** - Tests for base_batch (including column validation)
3. **test_prevent_full_single.py** - Tests for full_single
4. **test_prevent_full_batch.py** - Tests for full_batch
5. **test_prevent_uacr_single.py** - Tests for uacr_single
6. **test_prevent_uacr_batch.py** - Tests for uacr_batch
7. **test_prevent_hba1c_single.py** - Tests for hba1c_single
8. **test_prevent_hba1c_batch.py** - Tests for hba1c_batch
9. **test_prevent_sdi_single.py** - Tests for sdi_single
10. **test_prevent_sdi_batch.py** - Tests for sdi_batch

### Test Coverage

For each `*_single` function:
- Verify return type is `Dict[str, float]`
- Verify all 6 keys present
- Verify values are reasonable (0-100 range)
- Verify NaN handling for missing optional parameters

For each `*_batch` function:
- Verify return type is `pd.DataFrame`
- Verify correct number of rows (matches input)
- Verify correct 6 columns
- Verify column validation raises on missing required columns
- Verify column validation raises on missing model-specific columns
- Verify empty DataFrame returns empty DataFrame

---

## Update USAGE.md

Rewrite USAGE.md to use new API:
- Show single patient usage with `_single` variant
- Show batch usage with `_batch` variant
- Remove all references to old API

---

## References

- Original API: `specs/01-aha-prevent-python-module.md`
- Khan et al. (2024) "Development and Validation of the American Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT) Equations." *Circulation*, 149(6), 430-449.