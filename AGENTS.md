# pyAHAPrevent — Agent Guide

## Project Overview

Python port of the AHA PREVENT cardiovascular risk equations (Khan et al.,
2024). The package exposes five model variants (base, uacr, hba1c, sdi, full)
and predicts 10-year and 30-year risk for Total CVD, ASCVD, and Heart Failure.

## Authoritative Documents

| Document | Role |
|----------|------|
| `specs/01-aha-prevent-python-module.md` | Mathematical equations, standardized terms, full coefficient tables, validation rules reference. |
| `specs/02-batch-api.md` | Public API shape (10 functions: 5 `*_single` + 5 `*_batch`). |
| `specs/03-rewrite-plan.md` | Internal architecture, vectorization strategy, complete validation implementation, ground-truth test data. |
| `references/AHAprevent/` | Read-only upstream R package. Source of truth for coefficients and expected behavior. |
| `references/AHAprevent/inst/doc/AHAprevent.html` | Rendered R vignette providing ground-truth numerical output used by tests. |

## Core Architecture

All files in `pyahaprevent/` are capped at 200 lines (project guideline).

```
pyahaprevent/
  __init__.py          re-exports the 10 public functions
  api.py               10 public wrappers (prevent_{model}_{single,batch})
  _pipeline.py         run_single / run_batch shared pipeline
  core.py              compute_risks: fully vectorized log-odds -> risk%
  terms.py             build_terms: numpy-vectorized standardization
  validation.py        apply_masks: post-computation NaN masking (15 rules)
  coefficients.py      YAML loader (load_coefficients, get_coefficients)
  helpers.py           mmol_conversion, adjust_uacr, sdicat
  coefficients/
    base_{male,female}.yaml
    uacr_{male,female}.yaml
    hba1c_{male,female}.yaml
    sdi_{male,female}.yaml
    full_{male,female}.yaml
```

## Data Flow

```
raw inputs (scalars or arrays)
    │
    ▼ api.py:_single or _batch (from _pipeline.py)
coerce to length-N float ndarrays, package as dict
    │
    ▼ terms.build_terms(**inputs)
dict of standardized arrays:
  age_std, age_std_sq, nonhdl_cvd, nonhdl_ascvd, hdl_std,
  sbp_low, sbp_high, egfr_low, egfr_high, bmi_low, bmi_high,
  dm, smoking, bptreat, statin,
  log_uacr, uacr_is_nan, hba1c_dm, hba1c_nodm, hba1c_is_nan,
  sdi_t1, sdi_t2, sdi_is_nan
    │
    ▼ core.compute_risks(model, terms)
for each of 6 outcomes:
  - _cvd_ascvd_logor or _hf_logor (vectorized sum of coef·term)
  - _apply_addons (uacr / hba1c / sdi with np.where for missing path)
  - logor_to_risk (sigmoid × 100)
sex branching: compute full result for both coefficient sets, select via mask.
    │
    ▼ validation.apply_masks(df, **inputs)
15 masking rules (spec 03), each a vectorized boolean mask.
    │
    ▼ rename columns to prevent_{model}_{outcome}
return pandas.DataFrame
```

`*_single` calls wrap each scalar input into a length-1 array, run the same
pipeline, and return `df.iloc[0].to_dict()`.

## Public API (spec 02)

```python
prevent_{model}_single(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr,
                       bptreat, statin[, addon])    -> Dict[str, float]
prevent_{model}_batch(df: pd.DataFrame)             -> pd.DataFrame
```

`*_batch` raises `ValueError` only for missing DataFrame columns. It never
raises for out-of-range values; those produce `NaN` per the validation table.

## Validation Rules (spec 03)

| # | Input | Invalid condition | Masked outputs |
|---|-------|-------------------|----------------|
| 1 | sex | not in {0, 1} (incl. NaN) | all 6 |
| 2 | age | NaN, < 30, or > 79 | all 6 |
| 3 | age | in (59, 79] | 30yr_CVD, 30yr_ASCVD, 30yr_HF |
| 4 | tc | NaN or outside [130, 320] | CVD + ASCVD |
| 5 | hdl | NaN or outside [20, 100] | CVD + ASCVD |
| 6 | sbp | NaN or outside [90, 200] | all 6 |
| 7 | dm | not in {0, 1} | all 6 |
| 8 | smoking | not in {0, 1} | all 6 |
| 9 | egfr | NaN or <= 0 | all 6 |
| 10 | bptreat | not in {0, 1} | all 6 |
| 11 | statin | not in {0, 1} | CVD + ASCVD |
| 12 | bmi | NaN, < 18.5, or >= 40 | HF |
| 13 | uacr | present AND < 0 | all 6 (uacr/full only) |
| 14 | hba1c | present AND <= 0 | all 6 (hba1c/full only) |
| 15 | sdi | present AND not in {1..10} | all 6 (sdi/full only) |

NaN values for `uacr`/`hba1c`/`sdi` are **valid** — they trigger the
"missing coefficient" computation path. Only present-but-out-of-range values
produce all-NaN output.

## Coefficient Files

Each YAML file stores the coefficients for one (model, sex) combination. Keys:

- `10yr_CVD`, `10yr_ASCVD`, `10yr_HF`, `30yr_CVD`, `30yr_ASCVD`, `30yr_HF`
- Under each outcome: `intercept`, `age`, `nonhdl`, `hdl`, `sbp_low`, `sbp_high`,
  `dm`, `smoking`, `egfr_low`, `egfr_high`, `bptreat`, `statin`, `bptreat_sbp`,
  `statin_nonhdl`, `age_nonhdl`, `age_hdl`, `age_sbp`, `age_dm`, `age_smoking`,
  `age_egfr`. 30-year outcomes also include `age_sq`. HF outcomes replace the
  lipid terms with `bmi_low`, `bmi_high`, `age_bmi`. Add-on models include
  `uacr` + `uacr_missing`, `hba1c_dm` + `hba1c_nodm` + `hba1c_missing`, or
  `sdi_term1` + `sdi_term2` + `sdi_missing` as appropriate.

## Ground-Truth Test Data

Location: `tests/data/vignette_{base,uacr,hba1c,sdi,full}.csv` +
`tests/data/README.md` for provenance.

All values are extracted verbatim from the rendered R vignette HTML:
`references/AHAprevent/inst/doc/AHAprevent.html`. Tests assert
`np.isclose(actual, expected, rtol=1e-4)`. Empty cells in CSVs represent NaN.

## Test Suite (76 tests)

| File | Purpose |
|------|---------|
| `test_helpers.py` | Unit tests for helper functions |
| `test_terms.py` | Unit tests for standardized term builder |
| `test_validation.py` | One test per validation rule (15+ rules) |
| `test_prevent_{base,uacr,hba1c,sdi,full}.py` | Vignette-based numerical assertions |
| `test_batch_vs_single.py` | Property: batch == per-row single for all 5 models |
| `test_missing_optional.py` | Numerical verification of missing-coefficient path |
| `vignette_utils.py` | Shared helpers (load CSV, assert_frames_close) |

## Development Commands

```bash
pip install -e ".[dev]"
pytest tests/ -v
ruff check pyahaprevent/ tests/
ruff format pyahaprevent/ tests/
```

## Making Changes

1. **Never edit coefficients directly.** If a coefficient is wrong, trace back
   to the R source (`references/AHAprevent/R/AHA_prevent_equations.R`) and
   update the YAML only after verifying against the R source. Preferably use
   `python scripts/extract_r_coefficients.py --fix` which mechanically rewrites
   YAML files from R source.
2. **Never edit `references/`.** It is a read-only reference.
3. **Maintain the 200-line-per-file budget.** If a file grows, split it.
4. **Every change must keep all vignette tests passing** (they are the primary
   correctness guarantee).
5. **Validation rules are in a single place** (`validation.py`). Adding a new
   rule requires updating the spec-03 table, the implementation, and at least
   one test.
6. **Three small behavioural differences from R** are documented in
   `specs/03-rewrite-plan.md` under "Deviations from the R Reference". Two
   are masked by validation anyway; the third (stricter `sdi` validation) is
   a correctness improvement.

## Coefficient Audit

`scripts/extract_r_coefficients.py` parses `AHA_prevent_equations.R` and
verifies every YAML coefficient against the R source. Run:

```bash
python scripts/extract_r_coefficients.py          # dry run, report diffs
python scripts/extract_r_coefficients.py --fix    # rewrite YAMLs to match R
pytest tests/ -m audit                            # same check via pytest
```

The audit test is gated by the `audit` pytest marker and excluded from the
default test run (`addopts = "-m 'not audit'"` in pyproject.toml). In CI it
runs only as part of the manual `audit` workflow_dispatch job.

## References

- Khan et al. (2024). *Circulation*, 149(6), 430-449.
  https://doi.org/10.1161/CIRCULATIONAHA.123.067626
- Upstream R package: `references/AHAprevent/` (GPL-3).
