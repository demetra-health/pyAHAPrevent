# Spec 03: Rewrite Plan for `pyahaprevent`

## Goal

Rewrite the internals of the `pyahaprevent` package to eliminate structural and
correctness defects in the first implementation, while preserving the public API
defined in spec 02 and the mathematical definitions in spec 01.

## Relationship to Prior Specs

| Spec | Role | Status after this rewrite |
|------|------|---------------------------|
| **01** | Mathematical equations, standardized terms, full coefficient tables, validation rule table, reference test vectors. | **Authoritative** for math and coefficients. |
| **02** | Public API shape: `prevent_{model}_single` and `prevent_{model}_batch` (10 functions). | **Authoritative** for API. |
| **03** | Internal module architecture, vectorization strategy, complete validation implementation, ground-truth test data. | **Authoritative** for implementation structure. |

Spec 03 does not change any equation, coefficient, or public signature defined
in 01/02. It replaces the internal architecture only.

## Motivation (Defects in Prior Implementation)

| Category | Defect |
|----------|--------|
| Correctness | `mask_invalid_{uacr,hba1c,sdi,full}` silently delegated to `mask_invalid_base`, so `uacr<0`, `hba1c<=0`, `sdi` out of `1..10` were never masked. |
| Correctness | Range checks for `sex`, `age` (< 30 / > 79), 30yr age-band (`age > 59`), `tc`, `hdl`, `sbp`, `dm`, `smoking`, `egfr <= 0`, `bptreat`, `statin`, `bmi` were entirely absent. The R reference returns `NaN`; the Python implementation returned mathematically-correct-but-clinically-invalid numbers. |
| Correctness | `int(sex_arr[i])` was called before the `np.isnan()` guard, causing `ValueError` when `sex` was `NaN`. |
| Structure | `api.py` was 1592 lines (~8× the 200-line guideline). |
| Structure | Equation logic was duplicated across 5 `_compute_{model}_outcomes` functions. |
| Structure | A confusing nested loop (4 outer × 2 inner iterations) recomputed every CVD/ASCVD outcome twice. |
| Performance | Despite using numpy arrays, the inner loop was a Python `for i in range(N)` per-patient loop. No vectorization benefit. |
| Tests | No numerical assertions against R ground truth. Tests only checked types, lengths, column names, and NaN presence. |
| Docs | `README.md` showed the pre-spec-02 API. `AGENTS.md` described an architecture that no longer existed. |

## Module Architecture

```
pyahaprevent/
  __init__.py          ~30 lines   — re-export 10 public functions + __all__
  api.py               ~180 lines  — 10 thin public wrappers; column-schema validation
  core.py              ~170 lines  — compute_risks(): vectorized log-odds → risk driver
  terms.py             ~90 lines   — build standardized terms dict from raw inputs
  validation.py        ~180 lines  — complete range + NaN masking (all 14 rules from spec 01 §7)
  coefficients.py      ~50 lines   — YAML loader (replaces loader in equations.py)
  helpers.py           ~77 lines   — unchanged (mmol_conversion, adjust_uacr, sdicat)
  coefficients/*.yaml  — unchanged (10 files, verified against R source)
```

The former `equations.py` is split: the YAML loader moves to `coefficients.py`;
the `logor_to_risk` function moves into `core.py`. `equations.py` is removed.

Every Python source file in this package must stay at or under **200 lines**
per the project coding guidelines.

## Data Flow

```
Raw inputs (dict of np.ndarray)
    │
    ▼
terms.build_terms(**inputs)
    │   → returns dict of N-length arrays: age_std, age_std_sq, nonhdl_cvd,
    │     nonhdl_ascvd, hdl_std, sbp_low, sbp_high, egfr_low, egfr_high,
    │     bmi_low, bmi_high, dm, smoking, bptreat, statin, log_uacr,
    │     hba1c_dm, hba1c_nodm, sdi_t1, sdi_t2
    ▼
core.compute_risks(model, terms, addons, sex)
    │   → split by sex; for each outcome in [10yr_CVD, 10yr_ASCVD, 10yr_HF,
    │     30yr_CVD, 30yr_ASCVD, 30yr_HF]: compute logor = intercept + Σ(coef·term),
    │     convert with 100·sigmoid, combine female/male via boolean mask
    ▼
pd.DataFrame with 6 columns (outcomes), N rows
    │
    ▼
validation.apply_masks(df, **inputs)
    │   → apply all 14 masking rules in order, setting cells to NaN
    ▼
Rename columns to prevent_{model}_{outcome}; return DataFrame
```

For `*_single`: inputs are wrapped in length-1 arrays, the same pipeline runs,
and the resulting single row is converted to `dict[str, float]`.

For `*_batch`: the DataFrame is validated for required column names, then the
same pipeline runs on N rows.

## Vectorization Contract

- Every function in `terms.py`, `core.py`, `validation.py` operates on numpy
  arrays of length N (no per-patient Python loops).
- Sex branching is implemented with one boolean mask: compute the full set of
  outcomes using female coefficients AND the full set using male coefficients,
  then select with `np.where(sex == 1, female_result, male_result)`. This
  respects the different R coefficient sets while staying vectorized.
- The only loop in the package is over the 6 outcomes (a fixed small loop), not
  over patients.

## Model Add-on Declarative Configuration

```python
# in core.py
MODEL_ADDONS = {
    "base":  (),
    "uacr":  ("uacr",),
    "hba1c": ("hba1c",),
    "sdi":   ("sdi",),
    "full":  ("uacr", "hba1c", "sdi"),
}
```

Add-on contribution is applied once per outcome via a small per-addon function:

- `uacr`: if `uacr` is not NaN, add `coeff["uacr"] * log_uacr`; else add `coeff["uacr_missing"]`.
- `hba1c`: if `hba1c` is not NaN, add `coeff["hba1c_dm"] * (hba1c-5.3)*dm + coeff["hba1c_nodm"] * (hba1c-5.3)*(1-dm)`; else add `coeff["hba1c_missing"]`.
- `sdi`: if `sdi` is not NaN, add `coeff["sdi_term1"] * (2-t)*t + coeff["sdi_term2"] * (t-1)*0.5*t` where t = sdicat(sdi); else add `coeff["sdi_missing"]`.

All three add-ons are implemented in a vectorized NaN-aware form using
`np.where(is_nan, missing_const, present_term)`.

## Complete Validation Rules

Matches spec 01 §7.1 precisely. R behavior: return NaN for range violations,
never raise. Python behavior: same. (The only `ValueError` raised in this
package is from `*_batch` schema validation when required columns are absent
from the input DataFrame.)

| # | Input | Invalid Condition | Output cells set to NaN |
|---|-------|-------------------|-------------------------|
| 1 | `sex` | not in {0, 1} (including NaN) | ALL 6 |
| 2 | `age` | NaN, `< 30`, or `> 79` | ALL 6 |
| 3 | `age` | `> 59` and `<= 79` | 30yr_CVD, 30yr_ASCVD, 30yr_HF |
| 4 | `tc` | NaN, `< 130`, or `> 320` | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| 5 | `hdl` | NaN, `< 20`, or `> 100` | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| 6 | `sbp` | NaN, `< 90`, or `> 200` | ALL 6 |
| 7 | `dm` | not in {0, 1} (including NaN) | ALL 6 |
| 8 | `smoking` | not in {0, 1} (including NaN) | ALL 6 |
| 9 | `egfr` | NaN or `<= 0` | ALL 6 |
| 10 | `bptreat` | not in {0, 1} (including NaN) | ALL 6 |
| 11 | `statin` | not in {0, 1} (including NaN) | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| 12 | `bmi` | NaN, `< 18.5`, or `>= 40` | 10yr_HF, 30yr_HF |
| 13 | `uacr` | not NaN AND `< 0` | ALL 6 (uacr/full only) |
| 14 | `hba1c` | not NaN AND `<= 0` | ALL 6 (hba1c/full only) |
| 15 | `sdi` | not NaN AND not in {1,2,...,10} | ALL 6 (sdi/full only) |

Note: rule 3 specifies a NaN mask that applies AFTER rule 2. Rules 13/14/15
only apply when the value is present and out of range; NaN values in these
fields are valid and trigger the "missing coefficient" computation path instead.

## Ground-Truth Test Data

Provenance: `references/AHAprevent/inst/doc/AHAprevent.html` (the compiled
vignette output produced by knitr when building the R package).

Extraction: the HTML includes the printed output of 5 `prevent_*` calls with
6-decimal precision. These values are copied verbatim into CSVs under
`tests/data/`:

```
tests/data/
  README.md               — provenance, precision, NaN convention, tolerance
  vignette_base.csv       — 1 row, from HTML lines 475-480
  vignette_uacr.csv       — 1 row, from HTML lines 483-488
  vignette_hba1c.csv      — 1 row, from HTML lines 492-497
  vignette_sdi.csv        — 1 row, from HTML lines 501-506
  vignette_full.csv       — 4 rows, from HTML lines 508-539
```

CSV conventions:
- All input and expected-output columns in a single file per model.
- Empty cells represent NaN (both for inputs and expected outputs).
- Numerical tolerance for tests: `rtol=1e-4`.

## Test Strategy

```
tests/
  test_helpers.py              — unchanged, existing numerical assertions
  test_terms.py                — new, unit tests for standardization
  test_validation.py           — new, one test per rule from the table above
  test_prevent_base.py         — vignette-based scalar + batch numerical assertions
  test_prevent_uacr.py         — vignette-based
  test_prevent_hba1c.py        — vignette-based
  test_prevent_sdi.py          — vignette-based
  test_prevent_full.py         — vignette-based scalar + 4-row batch
  test_batch_vs_single.py      — randomized consistency between single and batch
  test_missing_optional.py     — numerical verification of missing-coef path
```

Coverage guarantees:
1. **Numerical correctness**: every vignette example is asserted against R
   output with `rtol=1e-4`.
2. **Validation completeness**: every row of the 15-rule table has at least
   one dedicated test.
3. **API consistency**: `*_batch(df).iloc[i] == *_single(df.iloc[i].to_dict())`
   for random valid inputs.
4. **Missing-coefficient path**: calling with `uacr=NaN` / `hba1c=NaN` / `sdi=NaN`
   produces deterministic numbers matching hand-computed expectations from the
   YAML "missing" constants.

## Acceptance Criteria

- `ruff check pyahaprevent/` — clean.
- `pytest tests/ -v` — all tests green, including numerical assertions.
- No source file in `pyahaprevent/` exceeds 200 lines.
- `README.md`, `AGENTS.md` consistent with the new API and architecture.
- `USAGE.md` already aligned with spec 02, verified unchanged.
- `specs/01-*.md` and `specs/02-*.md` preserved as-is.

## Execution Order

1. Write this spec (`specs/03-rewrite-plan.md`).
2. Delete obsolete files: `api.py`, `validation.py`, `equations.py`, and 6
   stale test files.
3. Create `tests/data/*.csv` + `tests/data/README.md` (ground truth first, so
   tests can be written against it).
4. Implement modules in dependency order: `coefficients.py` → `terms.py` →
   `validation.py` → `core.py` → `api.py` → `__init__.py`.
5. Write new tests.
6. Rewrite `README.md` and `AGENTS.md`.
7. Run `ruff check` and `pytest`; fix any issues.

## References

- `specs/01-aha-prevent-python-module.md` — math and coefficients.
- `specs/02-batch-api.md` — public API shape.
- `references/AHAprevent/R/AHA_prevent_equations.R` — R source of truth.
- `references/AHAprevent/inst/doc/AHAprevent.html` — rendered vignette (ground
  truth for tests).

## Deviations from the R Reference

The Python port reproduces the R reference numerically to 6 decimals on every
vignette example and to bit-precision (`abs_tol=1e-10`) on all ~1500 equation
coefficients (verified by the optional `audit` CI job). Three small
behavioural differences are intentional:

### 1. `sdicat` for fractional input below 1

R `sdicat` returns `0` for any `0 < sdi < 1` via the `SDI > 0` lower bound.
Python returns `NaN` for the same input because it uses `sdi >= 1` per spec
01. End-to-end output is identical because validation rule 15 masks any
non-integer `sdi` in both implementations.

### 2. Validation rule 15 (`sdi` not in `{1..10}`)

The R check at `AHA_prevent_equations.R` line 2710 (and equivalents in the
other add-on model functions) is a buggy conjunction: for a numeric non-NA
`sdi = 11`, the outer negation short-circuits to `FALSE` and no masking is
applied. `sdicat(11)` then falls off the end returning invisible `NULL`,
and subsequent arithmetic yields garbage or `NaN`. The Python
implementation cleanly validates `sdi ∈ {1..10}` and returns all-NaN, which
matches the spec and is strictly more correct than R.

### 3. Non-numeric input coercion

R silently returns `NaN` when given a non-numeric argument (for example a
string). Python's `_to_float_array` raises `ValueError` at the input
boundary, which is more explicit and matches Python conventions. Downstream
validation for missing/out-of-range values is identical.

## Coefficient Audit Infrastructure

`scripts/extract_r_coefficients.py` parses the R source and extracts the
numeric value of every coefficient in every outcome of every (model, sex)
pair. `tests/test_coefficient_audit.py` diffs those ~1500 values against
the YAML files with `abs_tol=1e-10`. This test is marked
`pytest.mark.audit` and excluded from the default test run via
`pyproject.toml` `addopts`; it runs in CI only when the `audit` workflow
is manually triggered via `workflow_dispatch`.

`tests/test_coefficients_structure.py` complements the audit by verifying
every YAML has exactly the expected set of coefficient keys for its model
and outcome type. This is fast and runs in the default test suite.
