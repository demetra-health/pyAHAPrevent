# Proposal: Fix and Improve pyAHAPrevent

## Current State

- **Tests**: 26 passing, 3 failing
- **Implementation**: 5 public functions in `api.py`, helpers in `helpers.py`, equations in `equations.py`
- **Missing**: `validation.py` (required per spec)

## Issues

### 1. Missing Validation Layer (Critical)

The spec requires post-computation NaN masking based on input validity (Section 7). The R code validates inputs after computing equations and masks specific columns to NaN.

**Missing validations per spec:**
- `tc`: NaN or <130 or >320 → mask CVD/ASCVD columns
- `hdl`: NaN or <20 or >100 → mask CVD/ASCVD columns  
- `sbp`: NaN or <90 or >200 → mask ALL 6 columns
- `egfr`: NaN or ≤0 → mask ALL 6 columns
- `bmi`: NaN or <18.5 or ≥40 → mask HF columns only
- `statin`: NaN or not in {0,1} → mask CVD/ASCVD columns only
- `age`: >59 → mask 30-year columns; <30 or >79 → mask ALL

**Current behavior**: Equations compute with NaN inputs, producing NaN outputs via math operations, but this doesn't match the spec's explicit masking rules.

### 2. Incorrect Test Assertions (Medium)

Three tests have wrong column slicing:

**Test 1** (`test_missing_bmi_hf_nan`):
- Current: `assert all(pd.isna(val) for val in row[4:])` expects indices [4,5] all NaN
- Reality: row[4:] = [30yr_ASCVD, 30yr_HF], but 30yr_ASCVD should be computed (age=39 ≤59)
- Fix: Check row[2] and row[5] for HF only

**Test 2** (`test_missing_hdl_statin_cvd_ascvd_nan`):
- Current: `assert all(pd.isna(val) for val in row[:4])` expects indices [0,1,2,3] all NaN
- Reality: row[2] = 10yr_HF should be computed (bmi provided)
- Fix: Check [0,1,3,4] for CVD/ASCVD only, [2,5] for HF

**Test 3** (`test_full_model_with_nan_optional`):
- Current: expects all outputs numeric when uacr/hba1c/sdi are NaN
- Reality: Missing optional add-ons use "missing" coefficients, so should work
- This test may actually be correct - needs verification

### 3. Missing Range Validation (High)

The R code validates input ranges and masks outputs accordingly. Python doesn't implement this:

- No tc validation (130-320 mg/dL)
- No hdl validation (20-100 mg/dL)  
- No sbp validation (90-200 mmHg)
- No egfr validation (>0)
- No bmi validation (18.5-40)
- No age validation (30-79)

### 4. Code Organization (Medium)

Per spec, should have `validation.py` (~80 lines) but currently no validation file exists. The spec says validation is "post-computation NaN masking" which is currently missing.

## Proposed Fix

### Phase 1: Create validation.py

Create new `pyahaprevent/validation.py` with:

```python
def mask_invalid_outputs(results_df, sex, age, tc, hdl, sbp, dm, smoking, 
                         egfr, bptreat, statin, bmi, uacr=None, hba1c=None, sdi=None):
    """Apply input validity rules and mask output columns to NaN."""
    # Check sex, age, dm, smoking, bptreat, statin
    # Check tc, hdl, sbp, egfr ranges
    # Check bmi range (18.5-40)
    # For 30-year models, mask if age > 59
    # Return masked DataFrame
```

### Phase 2: Update prevent_base()

Add validation call after computing results in `prevent_base()`:

```python
def prevent_base(...):
    # ... existing computation ...
    results_df = pd.DataFrame(results)
    
    # Apply validation masks
    results_df = mask_invalid_outputs(
        results_df, sex, age, tc, hdl, sbp, dm, smoking, 
        egfr, bptreat, statin, bmi
    )
    
    return results_df
```

### Phase 3: Update prevent_uacr/hba1c/sdi/full()

Similarly update add-on models with their additional parameters.

### Phase 4: Fix Tests

Update test assertions to correctly check:

**Test 1** (BMI=NaN):
```python
# CVD/ASCVD should be numeric
assert all(not pd.isna(val) for val in [row[0], row[1], row[3], row[4]])
# HF should be NaN
assert all(pd.isna(val) for val in [row[2], row[5]])
```

**Test 2** (HDL/statin=NaN):
```python
# CVD/ASCVD should be NaN  
assert all(pd.isna(val) for val in [row[0], row[1], row[3], row[4]])
# HF should be numeric
assert all(not pd.isna(val) for val in [row[2], row[5]])
```

## Implementation Order

1. **validation.py** - Create validation module with all masking rules
2. **Update prevent_base()** - Add validation call, verify tests pass
3. **Update add-on models** - Apply same pattern to uacr/hba1c/sdi/full
4. **Fix test assertions** - Correct column slicing in tests
5. **Add range validation tests** - Test edge cases (tc=129, tc=321, etc.)

## Expected Outcomes

- All 29 tests pass
- Code matches R reference behavior
- Clear separation of concerns (computation vs validation)
- Proper validation of input ranges per spec

## Notes

- The spec explicitly separates "computation" from "validation" (Sections 8-9)
- Validation happens AFTER log-odds computation (Section 7.1)
- Missing optional parameters (uacr/hba1c/sdi) use "missing" coefficients, NOT masked
- Only explicit out-of-range NON-NaN values trigger masking (Section 7.2)
