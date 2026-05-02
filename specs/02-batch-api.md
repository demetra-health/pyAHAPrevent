# Spec 02: Batch API for AHA PREVENT

## Goal

Add efficient batch processing support to pyAHAPrevent while maintaining separate entry points for single-patient and batch use cases.

---

## Problem Statement

The current API (`prevent_base`, `prevent_full`, etc.) has inconsistent behavior:

- **Scalar inputs** (e.g., `age=50`): Returns DataFrame with 1 row - cumbersome for single-patient use
- **Array inputs** (e.g., `age=[50, 55]`): Returns DataFrame with N rows - works but not ideal for bulk data

Users typically want:
1. Simple API for single patient predictions
2. Efficient batch processing for multiple patients

---

## Solution: Separate Entry Points

Add two function variants for each model:

| Variant | Input | Output | Use Case |
|---------|-------|--------|----------|
| `_single` | Named parameters (scalars) | `Dict[str, float]` | Single patient prediction |
| `_batch` | `pd.DataFrame` with column names | `pd.DataFrame` | Batch processing |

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

### Column Name Mapping for Batch Input

For batch functions, the input DataFrame must have these column names:

| Parameter | Column Name | Type |
|-----------|-------------|------|
| sex | `sex` | int (0/1) |
| age | `age` | int/float |
| tc | `tc` | int/float |
| hdl | `hdl` | int/float |
| sbp | `sbp` | int/float |
| dm | `dm` | int (0/1) |
| smoking | `smoking` | int (0/1) |
| bmi | `bmi` | int/float |
| egfr | `egfr` | int/float |
| bptreat | `bptreat` | int (0/1) |
| statin | `statin` | int (0/1) |
| uacr | `uacr` | int/float (optional, for UACR/full) |
| hba1c | `hba1c` | int/float (optional, for HbA1c/full) |
| sdi | `sdi` | int (1-10, optional for SDI/full) |

### Output Column Names (Batch)

Same as current API:
- `{model}_10yr_CVD`
- `{model}_10yr_ASCVD`
- `{model}_10yr_HF`
- `{model}_30yr_CVD`
- `{model}_30yr_ASCVD`
- `{model}_30yr_HF`

---

## Implementation Strategy

### Batch Implementation Efficiency

The batch function should NOT iterate row-by-row. Instead, it should:

1. Extract arrays from DataFrame columns
2. Call the existing scalar/array implementation once
3. Return the result DataFrame

```python
def prevent_base_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Batch prediction from DataFrame."""
    return prevent_base(
        sex=df['sex'].values,
        age=df['age'].values,
        tc=df['tc'].values,
        hdl=df['hdl'].values,
        sbp=df['sbp'].values,
        dm=df['dm'].values,
        smoking=df['smoking'].values,
        bmi=df['bmi'].values,
        egfr=df['egfr'].values,
        bptreat=df['bptreat'].values,
        statin=df['statin'].values,
    )
```

This ensures:
- Vectorized computation (no Python-level loop)
- Same performance as array input
- Code reuse - no duplication of calculation logic

### Single Implementation

The `_single` variant should be a thin wrapper:

```python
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
    result = prevent_base(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin)
    return result.iloc[0].to_dict()
```

This ensures:
- Same calculation as existing API (no code duplication)
- Simple return type (dict instead of DataFrame)

---

## Deprecation Strategy

After implementing `_single` and `_batch` variants:

1. **Keep existing `prevent_*` functions** for backward compatibility
2. **Optionally deprecate** in future version (not in this spec)

Users can migrate at their own pace:
- Single patient: Use `prevent_base_single()` instead of `prevent_base(sex=0, age=50, ...)`
- Batch: Use `prevent_base_batch(df)` instead of `prevent_base(sex=df['sex'], ...)`

---

## File Structure

```
pyahaprevent/
  __init__.py              # Export new functions
  api.py                   # Add _single and _batch variants
  ...
```

### Additions to `__init__.py`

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
    # Existing exports
    "prevent_base",
    "prevent_full",
    ...
    # New exports
    "prevent_base_single",
    "prevent_base_batch",
    ...
]
```

---

## Testing

Add tests for:

1. **Single variants**: Verify return type is dict with correct keys/values
2. **Batch variants**: Verify return DataFrame has correct shape and column names
3. **Edge cases**: Empty DataFrame, missing columns raise appropriate errors

---

## References

- Current API: `specs/01-aha-prevent-python-module.md`
- Khan et al. (2024) "Development and Validation of the American Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT) Equations." *Circulation*, 149(6), 430-449.