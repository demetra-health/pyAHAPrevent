# Spec 01: AHA PREVENT Python Module

## Goal

Port the AHA PREVENT cardiovascular risk equations from the reference R package
(`references/AHAprevent/`) to a Python module (`pyahaprevent`) that can be
imported into other projects.

**Reference**: Khan et al. (2024) "Development and Validation of the American
Heart Association Predicting Risk of Cardiovascular Disease EVENTs (PREVENT)
Equations." *Circulation*, 149(6), 430-449.

---

## 1. Public API

Five top-level functions, each returning a `pd.DataFrame`:

```python
from pyahaprevent import prevent_base, prevent_full, prevent_uacr, prevent_hba1c, prevent_sdi

# Base model (11 parameters)
prevent_base(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin) -> pd.DataFrame

# Base + UACR (12 parameters)
prevent_uacr(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, uacr) -> pd.DataFrame

# Base + HbA1c (12 parameters)
prevent_hba1c(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, hba1c) -> pd.DataFrame

# Base + SDI (12 parameters)
prevent_sdi(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, sdi) -> pd.DataFrame

# Full model (14 parameters)
prevent_full(sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr, bptreat, statin, uacr, hba1c, sdi) -> pd.DataFrame
```

### 1.1 Input Types

Each parameter accepts:
- A Python `int` or `float` scalar
- A Python `list` of numbers
- A `numpy.ndarray`

All inputs are coerced to `numpy.ndarray` of `float64` internally. Python `None`
and `float('nan')` are both treated as NaN (equivalent to R's `NA`).

When arrays are passed, all arrays must have the same length. A scalar input is
broadcast to match the array length.

### 1.2 Output

A `pandas.DataFrame` with one row per input element and 6 columns:

| Column Name | Description |
|---|---|
| `prevent_{model}_10yr_CVD` | Predicted 10-year Total CVD risk (%) |
| `prevent_{model}_10yr_ASCVD` | Predicted 10-year ASCVD risk (%) |
| `prevent_{model}_10yr_HF` | Predicted 10-year Heart Failure risk (%) |
| `prevent_{model}_30yr_CVD` | Predicted 30-year Total CVD risk (%) |
| `prevent_{model}_30yr_ASCVD` | Predicted 30-year ASCVD risk (%) |
| `prevent_{model}_30yr_HF` | Predicted 30-year Heart Failure risk (%) |

Where `{model}` is `base`, `full`, `uacr`, `hba1c`, or `sdi`.

Values are absolute risk in percent. Invalid/out-of-range inputs produce `NaN`.

### 1.3 Dependencies

- `numpy` -- array operations
- `pandas` -- DataFrame output
- `pyyaml` -- coefficient loading

Dev dependencies: `pytest`, `ruff`

---

## 2. Project Structure

```
pyAHAPrevent/
  pyahaprevent/
    __init__.py                  # Imports and re-exports the 5 public functions
    api.py                       # The 5 public functions (input coercion, dispatch)
    equations.py                 # Core log-odds computation engine
    helpers.py                   # sdicat(), mmol_conversion(), adjust_uacr()
    validation.py                # Post-computation NaN masking
    coefficients/
      base_female.yaml
      base_male.yaml
      full_female.yaml
      full_male.yaml
      uacr_female.yaml
      uacr_male.yaml
      hba1c_female.yaml
      hba1c_male.yaml
      sdi_female.yaml
      sdi_male.yaml
  tests/
    test_helpers.py
    test_validation.py
    test_prevent_base.py
    test_prevent_full.py
    test_prevent_uacr.py
    test_prevent_hba1c.py
    test_prevent_sdi.py
    test_vectorized.py
  pyproject.toml
```

Each source file must stay under 200 lines per the coding guidelines.

---

## 3. Helper Functions (`helpers.py`)

### 3.1 `mmol_conversion(cholesterol)`

Converts cholesterol from mg/dL to mmol/L.

```
mmol_conversion(x) = 0.02586 * x
```

Operates element-wise on numpy arrays.

**R reference** (line 35):
```r
mmol_conversion <- function(cholesterol) { m = 0.02586 * cholesterol; return(m) }
```

### 3.2 `adjust_uacr(uacr)`

Floors any UACR value in the range `[0, 0.1)` up to `0.1`. Values >= 0.1 are
returned as-is. NaN values remain NaN.

```
adjust_uacr(x) = 0.1   if 0 <= x < 0.1
adjust_uacr(x) = x     if x >= 0.1
adjust_uacr(x) = NaN   if x is NaN
```

Operates element-wise on numpy arrays.

**R reference** (lines 48-56):
```r
adjust <- function(UACR) {
  if (!is.na(UACR)) {
    if (UACR >= 0.1) { return(UACR) }
    else if (0 <= UACR & UACR < 0.1) { return(0.1) }
  }
}
```

### 3.3 `sdicat(sdi)`

Converts SDI decile (integer 1-10) to a tertile category (0, 1, or 2).

```
sdicat(x) = 0   if 1 <= x < 4    (deciles 1, 2, 3)
sdicat(x) = 1   if 4 <= x < 7    (deciles 4, 5, 6)
sdicat(x) = 2   if 7 <= x <= 10  (deciles 7, 8, 9, 10)
sdicat(x) = NaN if x is NaN
```

Operates element-wise on numpy arrays.

**R reference** (lines 12-22):
```r
sdicat <- function(SDI) {
  if (!is.na(SDI)) {
    if (SDI > 0 & SDI < 4) { return(0) }
    else if (SDI >= 4 & SDI < 7) { return(1) }
    else if (SDI >= 7 & SDI <= 10) { return(2) }
  }
}
```

---

## 4. Equation Structure

### 4.1 General Formula

For each model, sex, and outcome, the risk is computed as:

```
logor = intercept + sum(coefficient_i * term_i)
risk_percent = 100 * exp(logor) / (1 + exp(logor))
```

This is the logistic (sigmoid) function scaled to percent.

### 4.2 Standardized Terms

All models use these standardized predictor terms built from raw inputs:

| Term Name | Formula | Used In |
|---|---|---|
| `age_std` | `(age - 55) / 10` | All outcomes |
| `age_std_sq` | `((age - 55) / 10) ^ 2` | 30yr outcomes only |
| `nonhdl_cvd` | `mmol_conversion(tc - hdl) - 3.5` | CVD outcomes (base model) |
| `nonhdl_ascvd` | `(mmol_conversion(tc) - mmol_conversion(hdl)) - 3.5` | ASCVD outcomes (base model), all CVD+ASCVD outcomes (other models) |
| `hdl_std` | `(mmol_conversion(hdl) - 1.3) / 0.3` | CVD + ASCVD outcomes |
| `sbp_low` | `(min(sbp, 110) - 110) / 20` | All outcomes |
| `sbp_high` | `(max(sbp, 110) - 130) / 20` | All outcomes |
| `egfr_low` | `(min(egfr, 60) - 60) / (-15)` | All outcomes |
| `egfr_high` | `(max(egfr, 60) - 90) / (-15)` | All outcomes |
| `bmi_low` | `(min(bmi, 30) - 25) / 5` | HF outcomes only |
| `bmi_high` | `(max(bmi, 30) - 30) / 5` | HF outcomes only |
| `log_uacr` | `log(adjust_uacr(uacr))` | UACR and Full models |
| `hba1c_dm` | `(hba1c - 5.3) * dm` | HbA1c and Full models |
| `hba1c_nodm` | `(hba1c - 5.3) * (1 - dm)` | HbA1c and Full models |
| `sdi_term1` | `(2 - sdicat(sdi)) * sdicat(sdi)` | SDI and Full models |
| `sdi_term2` | `(sdicat(sdi) - 1) * (0.5 * sdicat(sdi))` | SDI and Full models |

**CRITICAL NOTE on non-HDL cholesterol computation:**

In the **base model only**, there is a subtle difference between CVD and ASCVD
outcomes:
- **CVD outcomes** use: `mmol_conversion(tc - hdl)` -- subtract first, then convert
- **ASCVD outcomes** use: `mmol_conversion(tc) - mmol_conversion(hdl)` -- convert each, then subtract

Since `mmol_conversion` is linear (`0.02586 * x`), these are mathematically
identical. However, for bit-exact matching with the R reference, preserve the
original form.

In **all other models** (uacr, hba1c, sdi, full), both CVD and ASCVD outcomes
use the second form: `mmol_conversion(tc) - mmol_conversion(hdl)`.

### 4.3 Equation Template: CVD and ASCVD Outcomes

For **10yr** CVD/ASCVD outcomes:

```
logor = intercept
  + coeff_age       * age_std
  + coeff_nonhdl    * nonhdl_std           # see note on which form
  + coeff_hdl       * hdl_std
  + coeff_sbp_low   * sbp_low
  + coeff_sbp_high  * sbp_high
  + coeff_dm        * dm
  + coeff_smoking   * smoking
  + coeff_egfr_low  * egfr_low
  + coeff_egfr_high * egfr_high
  + coeff_bptreat   * bptreat
  + coeff_statin    * statin
  + coeff_bptreat_sbp   * bptreat * sbp_high
  + coeff_statin_nonhdl * statin * nonhdl_std
  + coeff_age_nonhdl    * age_std * nonhdl_std
  + coeff_age_hdl       * age_std * hdl_std
  + coeff_age_sbp       * age_std * sbp_high
  + coeff_age_dm        * age_std * dm
  + coeff_age_smoking   * age_std * smoking
  + coeff_age_egfr      * age_std * egfr_low
  + [optional add-on terms]
```

For **30yr** CVD/ASCVD outcomes, the formula is the same but adds:
```
  + coeff_age_sq * age_std_sq
```

### 4.4 Equation Template: HF Outcomes

HF outcomes do **not** use cholesterol (tc, hdl, statin) terms but **do** use BMI
terms.

For **10yr** HF outcomes:

```
logor = intercept
  + coeff_age       * age_std
  + coeff_sbp_low   * sbp_low
  + coeff_sbp_high  * sbp_high
  + coeff_dm        * dm
  + coeff_smoking   * smoking
  + coeff_bmi_low   * bmi_low
  + coeff_bmi_high  * bmi_high
  + coeff_egfr_low  * egfr_low
  + coeff_egfr_high * egfr_high
  + coeff_bptreat   * bptreat
  + coeff_bptreat_sbp   * bptreat * sbp_high
  + coeff_age_sbp       * age_std * sbp_high
  + coeff_age_dm        * age_std * dm
  + coeff_age_smoking   * age_std * smoking
  + coeff_age_bmi       * age_std * bmi_high
  + coeff_age_egfr      * age_std * egfr_low
  + [optional add-on terms]
```

For **30yr** HF outcomes, add:
```
  + coeff_age_sq * age_std_sq
```

### 4.5 Optional Add-On Terms

For models that include UACR, HbA1c, and/or SDI, additional terms are appended.
Each optional variable has a **"present" path** (when value is not NaN) and a
**"missing" path** (a single constant added when value is NaN).

**UACR add-on** (used in uacr and full models):
```
if uacr is not NaN:
    + coeff_uacr * log(adjust_uacr(uacr))
else:
    + coeff_uacr_missing
```

**HbA1c add-on** (used in hba1c and full models):
```
if hba1c is not NaN:
    + coeff_hba1c_dm   * (hba1c - 5.3) * dm
    + coeff_hba1c_nodm * (hba1c - 5.3) * (1 - dm)
else:
    + coeff_hba1c_missing
```

**SDI add-on** (used in sdi and full models):
```
if sdi is not NaN:
    t = sdicat(sdi)
    + coeff_sdi_term1 * (2 - t) * t
    + coeff_sdi_term2 * (t - 1) * (0.5 * t)
else:
    + coeff_sdi_missing
```

---

## 5. YAML Coefficient File Format

Each YAML file stores coefficients for one model + one sex. There are 10 files
total: `{model}_{sex}.yaml` where model is `base|full|uacr|hba1c|sdi` and sex
is `female|male`.

### 5.1 Structure

Each file has 6 top-level keys (one per outcome): `10yr_CVD`, `10yr_ASCVD`,
`10yr_HF`, `30yr_CVD`, `30yr_ASCVD`, `30yr_HF`.

Under each outcome, coefficient names follow the term names from section 4.

**Example structure for a CVD/ASCVD 10yr outcome:**
```yaml
10yr_CVD:
  intercept: <float>
  age: <float>
  nonhdl: <float>
  hdl: <float>
  sbp_low: <float>
  sbp_high: <float>
  dm: <float>
  smoking: <float>
  egfr_low: <float>
  egfr_high: <float>
  bptreat: <float>
  statin: <float>
  bptreat_sbp: <float>
  statin_nonhdl: <float>
  age_nonhdl: <float>
  age_hdl: <float>
  age_sbp: <float>
  age_dm: <float>
  age_smoking: <float>
  age_egfr: <float>
```

**Additional keys for 30yr CVD/ASCVD outcomes:**
```yaml
  age_sq: <float>
```

**Structure for HF outcomes (no cholesterol terms, has BMI):**
```yaml
10yr_HF:
  intercept: <float>
  age: <float>
  sbp_low: <float>
  sbp_high: <float>
  dm: <float>
  smoking: <float>
  bmi_low: <float>
  bmi_high: <float>
  egfr_low: <float>
  egfr_high: <float>
  bptreat: <float>
  bptreat_sbp: <float>
  age_sbp: <float>
  age_dm: <float>
  age_smoking: <float>
  age_bmi: <float>
  age_egfr: <float>
```

**Additional keys for add-on models:**

For UACR model (and full): under each outcome, add:
```yaml
  uacr: <float>           # coefficient for log(adjust_uacr(uacr))
  uacr_missing: <float>   # constant used when uacr is NaN
```

For HbA1c model (and full): under each outcome, add:
```yaml
  hba1c_dm: <float>       # coefficient for (hba1c - 5.3) * dm
  hba1c_nodm: <float>     # coefficient for (hba1c - 5.3) * (1 - dm)
  hba1c_missing: <float>  # constant used when hba1c is NaN
```

For SDI model (and full): under each outcome, add:
```yaml
  sdi_term1: <float>      # coefficient for (2 - sdicat) * sdicat
  sdi_term2: <float>      # coefficient for (sdicat - 1) * (0.5 * sdicat)
  sdi_missing: <float>    # constant used when sdi is NaN
```

For the Full model, all three add-on groups are present in each outcome.

---

## 6. Complete Coefficient Tables

All coefficients below are extracted verbatim from the R source file
`references/AHAprevent/R/AHA_prevent_equations.R`.

### 6.1 Base Model -- Female (sex=1)

R source lines 102-222.

#### 10yr_CVD (lines 103-122)
```
intercept:       -3.307728
age:              0.7939329
nonhdl:           0.0305239
hdl:             -0.1606857
sbp_low:         -0.2394003
sbp_high:         0.360078
dm:               0.8667604
smoking:          0.5360739
egfr_low:         0.6045917
egfr_high:        0.0433769
bptreat:          0.3151672
statin:          -0.1477655
bptreat_sbp:     -0.0663612
statin_nonhdl:    0.1197879
age_nonhdl:      -0.0819715
age_hdl:          0.0306769
age_sbp:         -0.0946348
age_dm:          -0.27057
age_smoking:     -0.078715
age_egfr:        -0.1637806
```

#### 30yr_CVD (lines 124-144)
```
intercept:       -1.318827
age:              0.5503079
age_sq:          -0.0928369
nonhdl:           0.0409794
hdl:             -0.1663306
sbp_low:         -0.1628654
sbp_high:         0.3299505
dm:               0.6793894
smoking:          0.3196112
egfr_low:         0.1857101
egfr_high:        0.0553528
bptreat:          0.2894
statin:          -0.075688
bptreat_sbp:     -0.056367
statin_nonhdl:    0.1071019
age_nonhdl:      -0.0751438
age_hdl:          0.0301786
age_sbp:         -0.0998776
age_dm:          -0.3206166
age_smoking:     -0.1607862
age_egfr:        -0.1450788
```

#### 10yr_ASCVD (lines 146-163)
```
intercept:       -3.819975
age:              0.719883
nonhdl:           0.1176967
hdl:             -0.151185
sbp_low:         -0.0835358
sbp_high:         0.3592852
dm:               0.8348585
smoking:          0.4831078
egfr_low:         0.4864619
egfr_high:        0.0397779
bptreat:          0.2265309
statin:          -0.0592374
bptreat_sbp:     -0.0395762
statin_nonhdl:    0.0844423
age_nonhdl:      -0.0567839
age_hdl:          0.0325692
age_sbp:         -0.1035985
age_dm:          -0.2417542
age_smoking:     -0.0791142
age_egfr:        -0.1671492
```

#### 30yr_ASCVD (lines 165-185)
```
intercept:       -1.974074
age:              0.4669202
age_sq:          -0.0893118
nonhdl:           0.1256901
hdl:             -0.1542255
sbp_low:         -0.0018093
sbp_high:         0.322949
dm:               0.6296707
smoking:          0.268292
egfr_low:         0.100106
egfr_high:        0.0499663
bptreat:          0.1875292
statin:           0.0152476
bptreat_sbp:     -0.0276123
statin_nonhdl:    0.0736147
age_nonhdl:      -0.0521962
age_hdl:          0.0316918
age_sbp:         -0.1046101
age_dm:          -0.2727793
age_smoking:     -0.1530907
age_egfr:        -0.1299149
```

#### 10yr_HF (lines 187-203)
```
intercept:       -4.310409
age:              0.8998235
sbp_low:         -0.4559771
sbp_high:         0.3576505
dm:               1.038346
smoking:          0.583916
bmi_low:         -0.0072294
bmi_high:         0.2997706
egfr_low:         0.7451638
egfr_high:        0.0557087
bptreat:          0.3534442
bptreat_sbp:     -0.0981511
age_sbp:         -0.0946663
age_dm:          -0.3581041
age_smoking:     -0.1159453
age_bmi:         -0.003878
age_egfr:        -0.1884289
```

#### 30yr_HF (lines 205-222)
```
intercept:       -2.205379
age:              0.6254374
age_sq:          -0.0983038
sbp_low:         -0.3919241
sbp_high:         0.3142295
dm:               0.8330787
smoking:          0.3438651
bmi_low:          0.0594874
bmi_high:         0.2525536
egfr_low:         0.2981642
egfr_high:        0.0667159
bptreat:          0.333921
bptreat_sbp:     -0.0893177
age_sbp:         -0.0974299
age_dm:          -0.404855
age_smoking:     -0.1982991
age_bmi:         -0.0035619
age_egfr:        -0.1564215
```

### 6.2 Base Model -- Male (sex=0)

R source lines 224-346.

#### 10yr_CVD (lines 225-244)
```
intercept:       -3.031168
age:              0.7688528
nonhdl:           0.0736174
hdl:             -0.0954431
sbp_low:         -0.4347345
sbp_high:         0.3362658
dm:               0.7692857
smoking:          0.4386871
egfr_low:         0.5378979
egfr_high:        0.0164827
bptreat:          0.288879
statin:          -0.1337349
bptreat_sbp:     -0.0475924
statin_nonhdl:    0.150273
age_nonhdl:      -0.0517874
age_hdl:          0.0191169
age_sbp:         -0.1049477
age_dm:          -0.2251948
age_smoking:     -0.0895067
age_egfr:        -0.1543702
```

#### 30yr_CVD (lines 246-266)
```
intercept:       -1.148204
age:              0.4627309
age_sq:          -0.0984281
nonhdl:           0.0836088
hdl:             -0.1029824
sbp_low:         -0.2140352
sbp_high:         0.2904325
dm:               0.5331276
smoking:          0.2141914
egfr_low:         0.1155556
egfr_high:        0.0603775
bptreat:          0.232714
statin:          -0.0272112
bptreat_sbp:     -0.0384488
statin_nonhdl:    0.134192
age_nonhdl:      -0.0511759
age_hdl:          0.0165865
age_sbp:         -0.1101437
age_dm:          -0.2585943
age_smoking:     -0.1566406
age_egfr:        -0.1166776
```

#### 10yr_ASCVD (lines 268-286)
```
intercept:       -3.500655
age:              0.7099847
nonhdl:           0.1658663
hdl:             -0.1144285
sbp_low:         -0.2837212
sbp_high:         0.3239977
dm:               0.7189597
smoking:          0.3956973
egfr_low:         0.3690075
egfr_high:        0.0203619
bptreat:          0.2036522
statin:          -0.0865581
bptreat_sbp:     -0.0322916
statin_nonhdl:    0.114563
age_nonhdl:      -0.0300005
age_hdl:          0.0232747
age_sbp:         -0.0927024
age_dm:          -0.2018525
age_smoking:     -0.0970527
age_egfr:        -0.1217081
```

#### 30yr_ASCVD (lines 288-308)
```
intercept:       -1.736444
age:              0.3994099
age_sq:          -0.0937484
nonhdl:           0.1744643
hdl:             -0.120203
sbp_low:         -0.0665117
sbp_high:         0.2753037
dm:               0.4790257
smoking:          0.1782635
egfr_low:        -0.0218789
egfr_high:        0.0602553
bptreat:          0.1421182
statin:           0.0135996
bptreat_sbp:     -0.0218265
statin_nonhdl:    0.1013148
age_nonhdl:      -0.0312619
age_hdl:          0.020673
age_sbp:         -0.0920935
age_dm:          -0.2159947
age_smoking:     -0.1548811
age_egfr:        -0.0712547
```

#### 10yr_HF (lines 310-326)
```
intercept:       -3.946391
age:              0.8972642
sbp_low:         -0.6811466
sbp_high:         0.3634461
dm:               0.923776
smoking:          0.5023736
bmi_low:         -0.0485841
bmi_high:         0.3726929
egfr_low:         0.6926917
egfr_high:        0.0251827
bptreat:          0.2980922
bptreat_sbp:     -0.0497731
age_sbp:         -0.1289201
age_dm:          -0.3040924
age_smoking:     -0.1401688
age_bmi:          0.0068126
age_egfr:        -0.1797778
```

#### 30yr_HF (lines 328-345)
```
intercept:       -1.95751
age:              0.5681541
age_sq:          -0.1048388
sbp_low:         -0.4761564
sbp_high:         0.30324
dm:               0.6840338
smoking:          0.2656273
bmi_low:          0.0833107
bmi_high:         0.26999
egfr_low:         0.2541805
egfr_high:        0.0638923
bptreat:          0.2583631
bptreat_sbp:     -0.0391938
age_sbp:         -0.1269124
age_dm:          -0.3273572
age_smoking:     -0.2043019
age_bmi:         -0.0182831
age_egfr:        -0.1342618
```

### 6.3 Full Model -- Female (sex=1)

R source lines 621-791.

#### 10yr_CVD (lines 622-649)
```
intercept:       -3.860385
age:              0.7716794
nonhdl:           0.0062109
hdl:             -0.1547756
sbp_low:         -0.1933123
sbp_high:         0.3071217
dm:               0.496753
smoking:          0.466605
egfr_low:         0.4780697
egfr_high:        0.0529077
bptreat:          0.3034892
statin:          -0.1556524
bptreat_sbp:     -0.0667026
statin_nonhdl:    0.1061825
age_nonhdl:      -0.0742271
age_hdl:          0.0288245
age_sbp:         -0.0875188
age_dm:          -0.2267102
age_smoking:     -0.0676125
age_egfr:        -0.1493231
sdi_term1:        0.1361989
sdi_term2:        0.2261596
sdi_missing:      0.1804508
uacr:             0.1645922
uacr_missing:     0.0198413
hba1c_dm:         0.1298513
hba1c_nodm:       0.1412555
hba1c_missing:   -0.0031658
```

#### 10yr_ASCVD (lines 651-678)
```
intercept:       -4.291503
age:              0.7023067
nonhdl:           0.0898765
hdl:             -0.1407316
sbp_low:         -0.0256648
sbp_high:         0.314511
dm:               0.4799217
smoking:          0.4062049
egfr_low:         0.3847744
egfr_high:        0.0495174
bptreat:          0.2133861
statin:          -0.0678552
bptreat_sbp:     -0.0451416
statin_nonhdl:    0.0788187
age_nonhdl:      -0.0535985
age_hdl:          0.0291762
age_sbp:         -0.0961839
age_dm:          -0.2001466
age_smoking:     -0.0586472
age_egfr:        -0.1537791
sdi_term1:        0.1413965
sdi_term2:        0.228136
sdi_missing:      0.1588908
uacr:             0.1371824
uacr_missing:     0.0061613
hba1c_dm:         0.123192
hba1c_nodm:       0.1410572
hba1c_missing:    0.005866
```

#### 10yr_HF (lines 680-704)
```
intercept:       -4.896524
age:              0.884209
sbp_low:         -0.421474
sbp_high:         0.3002919
dm:               0.6170359
smoking:          0.5380269
bmi_low:         -0.0191335
bmi_high:         0.2764302
egfr_low:         0.5975847
egfr_high:        0.0654197
bptreat:          0.3313614
bptreat_sbp:     -0.1002304
age_sbp:         -0.0845363
age_dm:          -0.2989062
age_smoking:     -0.1111354
age_bmi:          0.0008104
age_egfr:        -0.1666635
sdi_term1:        0.1213034
sdi_term2:        0.2314147
sdi_missing:      0.1819138
uacr:             0.1948135
uacr_missing:     0.0395368
hba1c_dm:         0.176668
hba1c_nodm:       0.1614911
hba1c_missing:   -0.0010583
```

#### 30yr_CVD (lines 706-734)
```
intercept:       -1.748475
age:              0.5073749
age_sq:          -0.0981751
nonhdl:           0.0162303
hdl:             -0.1617147
sbp_low:         -0.1111241
sbp_high:         0.282946
dm:               0.4004069
smoking:          0.2918701
egfr_low:         0.1017102
egfr_high:        0.0622643
bptreat:          0.2872416
statin:          -0.0768135
bptreat_sbp:     -0.0557282
statin_nonhdl:    0.0917585
age_nonhdl:      -0.0679131
age_hdl:          0.029076
age_sbp:         -0.0907755
age_dm:          -0.2702118
age_smoking:     -0.1373216
age_egfr:        -0.1255864
sdi_term1:        0.1067741
sdi_term2:        0.1853138
sdi_missing:      0.1567115
uacr:             0.1028065
uacr_missing:    -0.0006181
hba1c_dm:         0.0925285
hba1c_nodm:       0.0975598
hba1c_missing:    0.0101713
```

#### 30yr_ASCVD (lines 736-764)
```
intercept:       -2.314066
age:              0.4386739
age_sq:          -0.0921956
nonhdl:           0.0977728
hdl:             -0.1453525
sbp_low:          0.0590925
sbp_high:         0.2862862
dm:               0.3669136
smoking:          0.2354695
egfr_low:         0.0354338
egfr_high:        0.0573093
bptreat:          0.1840085
statin:           0.0117504
bptreat_sbp:     -0.0331945
statin_nonhdl:    0.0664311
age_nonhdl:      -0.0492826
age_hdl:          0.0288888
age_sbp:         -0.0964709
age_dm:          -0.2279648
age_smoking:     -0.120405
age_egfr:        -0.1157635
sdi_term1:        0.1107632
sdi_term2:        0.1840367
sdi_missing:      0.1308962
uacr:             0.0810739
uacr_missing:    -0.0147785
hba1c_dm:         0.0794709
hba1c_nodm:       0.1002615
hba1c_missing:    0.017301
```

#### 30yr_HF (lines 766-791)
```
intercept:       -2.642208
age:              0.5927507
age_sq:          -0.1028754
sbp_low:         -0.3593781
sbp_high:         0.2628556
dm:               0.5113472
smoking:          0.347344
bmi_low:          0.0564656
bmi_high:         0.2363857
egfr_low:         0.1971295
egfr_high:        0.0735227
bptreat:          0.3219386
bptreat_sbp:     -0.0880321
age_sbp:         -0.0863132
age_dm:          -0.3425359
age_smoking:     -0.181405
age_bmi:          0.0031285
age_egfr:        -0.1356989
sdi_term1:        0.0847634
sdi_term2:        0.18397
sdi_missing:      0.1485802
uacr:             0.1273306
uacr_missing:     0.0167008
hba1c_dm:         0.1378342
hba1c_nodm:       0.1138832
hba1c_missing:    0.0138979
```

### 6.4 Full Model -- Male (sex=0)

R source lines 793-963.

#### 10yr_CVD (lines 794-821)
```
intercept:       -3.631387
age:              0.7847578
nonhdl:           0.0534485
hdl:             -0.0911282
sbp_low:         -0.4921973
sbp_high:         0.2972415
dm:               0.4527054
smoking:          0.3726641
egfr_low:         0.3886854
egfr_high:        0.0081661
bptreat:          0.2508052
statin:          -0.1538484
bptreat_sbp:     -0.0474695
statin_nonhdl:    0.1415382
age_nonhdl:      -0.0436455
age_hdl:          0.0199549
age_sbp:         -0.1022686
age_dm:          -0.1762507
age_smoking:     -0.0715873
age_egfr:        -0.1428668
sdi_term1:        0.0802431
sdi_term2:        0.275073
sdi_missing:      0.144759
uacr:             0.1772853
uacr_missing:     0.1095674
hba1c_dm:         0.1165698
hba1c_nodm:       0.1048297
hba1c_missing:   -0.0230072
```

#### 10yr_ASCVD (lines 823-850)
```
intercept:       -3.969788
age:              0.7128741
nonhdl:           0.1465201
hdl:             -0.1125794
sbp_low:         -0.3387216
sbp_high:         0.2980252
dm:               0.399583
smoking:          0.3379111
egfr_low:         0.2582604
egfr_high:        0.0147769
bptreat:          0.1686621
statin:          -0.1073619
bptreat_sbp:     -0.0381038
statin_nonhdl:    0.1034169
age_nonhdl:      -0.0228755
age_hdl:          0.0267453
age_sbp:         -0.0897449
age_dm:          -0.1497464
age_smoking:     -0.077206
age_egfr:        -0.1198368
sdi_term1:        0.0651121
sdi_term2:        0.2676683
sdi_missing:      0.1388492
uacr:             0.1375837
uacr_missing:     0.0652944
hba1c_dm:         0.101282
hba1c_nodm:       0.1092726
hba1c_missing:   -0.0112852
```

#### 10yr_HF (lines 852-876)
```
intercept:       -4.663513
age:              0.9095703
sbp_low:         -0.6765184
sbp_high:         0.3111651
dm:               0.5535052
smoking:          0.4326811
bmi_low:         -0.0854286
bmi_high:         0.3551736
egfr_low:         0.5102245
egfr_high:        0.015472
bptreat:          0.2570964
bptreat_sbp:     -0.0591177
age_sbp:         -0.1219056
age_dm:          -0.2437577
age_smoking:     -0.105363
age_bmi:          0.0037907
age_egfr:        -0.1660207
sdi_term1:        0.1106372
sdi_term2:        0.3371204
sdi_missing:      0.1694628
uacr:             0.2164607
uacr_missing:     0.1702805
hba1c_dm:         0.148297
hba1c_nodm:       0.1234088
hba1c_missing:   -0.0234637
```

#### 30yr_CVD (lines 878-906)
```
intercept:       -1.504558
age:              0.4427595
age_sq:          -0.1064108
nonhdl:           0.0629381
hdl:             -0.1015427
sbp_low:         -0.2542326
sbp_high:         0.2549679
dm:               0.333835
smoking:          0.1873833
egfr_low:         0.0246102
egfr_high:        0.0552014
bptreat:          0.1979729
statin:          -0.0407714
bptreat_sbp:     -0.0365522
statin_nonhdl:    0.1232822
age_nonhdl:      -0.0441334
age_hdl:          0.0177865
age_sbp:         -0.1046657
age_dm:          -0.2116113
age_smoking:     -0.1277905
age_egfr:        -0.0955922
sdi_term1:        0.0256704
sdi_term2:        0.1887637
sdi_missing:      0.089241
uacr:             0.0894596
uacr_missing:     0.0710124
hba1c_dm:         0.0676202
hba1c_nodm:       0.063409
hba1c_missing:    0.0038783
```

#### 30yr_ASCVD (lines 908-936)
```
intercept:       -1.985368
age:              0.3743566
age_sq:          -0.0995499
nonhdl:           0.1544808
hdl:             -0.1215297
sbp_low:         -0.1083968
sbp_high:         0.2555179
dm:               0.2696998
smoking:          0.1628432
egfr_low:        -0.077507
egfr_high:        0.0583407
bptreat:          0.1120322
statin:          -0.0025063
bptreat_sbp:     -0.0256116
statin_nonhdl:    0.0886745
age_nonhdl:      -0.0254507
age_hdl:          0.0244639
age_sbp:         -0.0869146
age_dm:          -0.165745
age_smoking:     -0.1244714
age_egfr:        -0.0624552
sdi_term1:        0.015675
sdi_term2:        0.1864231
sdi_missing:      0.0845697
uacr:             0.0560171
uacr_missing:     0.0252244
hba1c_dm:         0.0501422
hba1c_nodm:       0.0722905
hba1c_missing:    0.0114945
```

#### 30yr_HF (lines 938-963)
```
intercept:       -2.425439
age:              0.5478829
age_sq:          -0.1111928
sbp_low:         -0.4547346
sbp_high:         0.2527602
dm:               0.4385384
smoking:          0.2397952
bmi_low:          0.0640931
bmi_high:         0.2643081
egfr_low:         0.1354588
egfr_high:        0.0570689
bptreat:          0.220666
bptreat_sbp:     -0.0436769
age_sbp:         -0.1168376
age_dm:          -0.2730055
age_smoking:     -0.1573691
age_bmi:         -0.0174998
age_egfr:        -0.1128676
sdi_term1:        0.057746
sdi_term2:        0.2446441
sdi_missing:      0.1076782
uacr:             0.1233486
uacr_missing:     0.1274796
hba1c_dm:         0.0985062
hba1c_nodm:       0.0804844
hba1c_missing:    0.0022806
```

### 6.5 UACR Model -- Female (sex=1)

R source lines 1268-1402.

#### 10yr_CVD (lines 1269-1290)
```
intercept:       -3.738341
age:              0.7969249
nonhdl:           0.0256635
hdl:             -0.1588107
sbp_low:         -0.2255701
sbp_high:         0.3396649
dm:               0.8047515
smoking:          0.5285338
egfr_low:         0.4803511
egfr_high:        0.0434472
bptreat:          0.2985207
statin:          -0.1497787
bptreat_sbp:     -0.0742889
statin_nonhdl:    0.106756
age_nonhdl:      -0.0778126
age_hdl:          0.0306768
age_sbp:         -0.0907168
age_dm:          -0.2705122
age_smoking:     -0.0830564
age_egfr:        -0.1389249
uacr:             0.1793037
uacr_missing:     0.0132073
```

#### 10yr_ASCVD (lines 1292-1313)
```
intercept:       -4.174614
age:              0.7201999
nonhdl:           0.1135771
hdl:             -0.1493506
sbp_low:         -0.0726677
sbp_high:         0.3436259
dm:               0.7773094
smoking:          0.4746662
egfr_low:         0.3824646
egfr_high:        0.0394178
bptreat:          0.2125182
statin:          -0.0603046
bptreat_sbp:     -0.0466053
statin_nonhdl:    0.0733118
age_nonhdl:      -0.0534262
age_hdl:          0.0325689
age_sbp:         -0.0999887
age_dm:          -0.2411762
age_smoking:     -0.0826941
age_egfr:        -0.1444737
uacr:             0.1501217
uacr_missing:     0.0050257
```

#### 10yr_HF (lines 1315-1333)
```
intercept:       -4.841506
age:              0.9145975
sbp_low:         -0.4441346
sbp_high:         0.3260323
dm:               0.9611365
smoking:          0.5755787
bmi_low:          0.0008831
bmi_high:         0.2988964
egfr_low:         0.5915291
egfr_high:        0.0556823
bptreat:          0.3314097
bptreat_sbp:     -0.1078596
age_sbp:         -0.0875231
age_dm:          -0.356859
age_smoking:     -0.1220248
age_bmi:         -0.0053637
age_egfr:        -0.1610389
uacr:             0.2197281
uacr_missing:     0.0326667
```

#### 30yr_CVD (lines 1335-1357)
```
intercept:       -1.583738
age:              0.5491768
age_sq:          -0.0937311
nonhdl:           0.0359847
hdl:             -0.1642965
sbp_low:         -0.1483404
sbp_high:         0.313353
dm:               0.6253766
smoking:          0.3147172
egfr_low:         0.1094663
egfr_high:        0.0550705
bptreat:          0.2782433
statin:          -0.0786239
bptreat_sbp:     -0.0628947
statin_nonhdl:    0.093204
age_nonhdl:      -0.0710685
age_hdl:          0.0306363
age_sbp:         -0.0951455
age_dm:          -0.3168231
age_smoking:     -0.1636391
age_egfr:        -0.1265483
uacr:             0.1142251
uacr_missing:    -0.0055863
```

#### 30yr_ASCVD (lines 1359-1381)
```
intercept:       -2.178888
age:              0.4629669
age_sq:          -0.0902777
nonhdl:           0.1215214
hdl:             -0.1522069
sbp_low:          0.0092679
sbp_high:         0.3113609
dm:               0.581256
smoking:          0.263167
egfr_low:         0.0391726
egfr_high:        0.0492959
bptreat:          0.1786178
statin:           0.0131058
bptreat_sbp:     -0.0325135
statin_nonhdl:    0.0617093
age_nonhdl:      -0.0489189
age_hdl:          0.0321079
age_sbp:         -0.1003185
age_dm:          -0.2684574
age_smoking:     -0.1547301
age_egfr:        -0.1130703
uacr:             0.0903471
uacr_missing:    -0.0145818
```

#### 30yr_HF (lines 1383-1402)
```
intercept:       -2.538952
age:              0.6319513
age_sq:          -0.1009284
sbp_low:         -0.3787175
sbp_high:         0.2863393
dm:               0.7631221
smoking:          0.3355843
bmi_low:          0.0677084
bmi_high:         0.2517238
egfr_low:         0.1940067
egfr_high:        0.0664006
bptreat:          0.3171436
bptreat_sbp:     -0.0970661
age_sbp:         -0.0896239
age_dm:          -0.400743
age_smoking:     -0.2042041
age_bmi:         -0.0054699
age_egfr:        -0.13602
uacr:             0.1486028
uacr_missing:     0.011608
```

### 6.6 UACR Model -- Male (sex=0)

R source lines 1404-1538.

#### 10yr_CVD (lines 1405-1426)
```
intercept:       -3.510705
age:              0.7768655
nonhdl:           0.0659949
hdl:             -0.0951111
sbp_low:         -0.420667
sbp_high:         0.3120151
dm:               0.698521
smoking:          0.4314669
egfr_low:         0.3841364
egfr_high:        0.009384
bptreat:          0.2676494
statin:          -0.1390966
bptreat_sbp:     -0.0579315
statin_nonhdl:    0.1383719
age_nonhdl:      -0.0488332
age_hdl:          0.0200406
age_sbp:         -0.102454
age_dm:          -0.2236355
age_smoking:     -0.089485
age_egfr:        -0.1321848
uacr:             0.1887974
uacr_missing:     0.0916979
```

#### 10yr_ASCVD (lines 1428-1449)
```
intercept:       -3.85146
age:              0.7141718
nonhdl:           0.1602194
hdl:             -0.1139086
sbp_low:         -0.2719456
sbp_high:         0.3058719
dm:               0.6600631
smoking:          0.3884022
egfr_low:         0.2466316
egfr_high:        0.0151852
bptreat:          0.186167
statin:          -0.0894395
bptreat_sbp:     -0.0411884
statin_nonhdl:    0.1058212
age_nonhdl:      -0.028089
age_hdl:          0.0240427
age_sbp:         -0.0912325
age_dm:          -0.2004894
age_smoking:     -0.096936
age_egfr:        -0.1022867
uacr:             0.1510073
uacr_missing:     0.0556
```

#### 10yr_HF (lines 1451-1469)
```
intercept:       -4.556907
age:              0.9111795
sbp_low:         -0.6693649
sbp_high:         0.3290082
dm:               0.8377655
smoking:          0.4978917
bmi_low:         -0.042749
bmi_high:         0.3624165
egfr_low:         0.5075796
egfr_high:        0.0137716
bptreat:          0.2739963
bptreat_sbp:     -0.0645712
age_sbp:         -0.1230039
age_dm:          -0.3013297
age_smoking:     -0.1410318
age_bmi:          0.0021531
age_egfr:        -0.1548018
uacr:             0.2306299
uacr_missing:     0.1472194
```

#### 30yr_CVD (lines 1471-1493)
```
intercept:       -1.398727
age:              0.464491
age_sq:          -0.0998895
nonhdl:           0.0757606
hdl:             -0.1031778
sbp_low:         -0.1990714
sbp_high:         0.2715816
dm:               0.4754637
smoking:          0.2069672
egfr_low:         0.0331103
egfr_high:        0.0540474
bptreat:          0.2189911
statin:          -0.0331044
bptreat_sbp:     -0.04534
statin_nonhdl:    0.1214535
age_nonhdl:      -0.0483995
age_hdl:          0.0178997
age_sbp:         -0.1059324
age_dm:          -0.2492861
age_smoking:     -0.1561543
age_egfr:        -0.1012429
uacr:             0.1007571
uacr_missing:     0.0572456
```

#### 30yr_ASCVD (lines 1495-1517)
```
intercept:       -1.873449
age:              0.3995607
age_sq:          -0.094557
nonhdl:           0.1686692
hdl:             -0.1202145
sbp_low:         -0.0555561
sbp_high:         0.2633566
dm:               0.4362036
smoking:          0.1716233
egfr_low:        -0.0775282
egfr_high:        0.0561236
bptreat:          0.1319331
statin:           0.0102428
bptreat_sbp:     -0.0269294
statin_nonhdl:    0.0920557
age_nonhdl:      -0.0297021
age_hdl:          0.0217935
age_sbp:         -0.0893347
age_dm:          -0.2081467
age_smoking:     -0.1542716
age_egfr:        -0.0597254
uacr:             0.0684872
uacr_missing:     0.0193962
```

#### 30yr_HF (lines 1519-1538)
```
intercept:       -2.314872
age:              0.5750236
age_sq:          -0.1062268
sbp_low:         -0.4633994
sbp_high:         0.2742874
dm:               0.612208
smoking:          0.2614987
bmi_low:          0.0895459
bmi_high:         0.2632424
egfr_low:         0.1430472
egfr_high:        0.0535184
bptreat:          0.2417468
bptreat_sbp:     -0.0498574
age_sbp:         -0.1193827
age_dm:          -0.316651
age_smoking:     -0.2046122
age_bmi:         -0.0216878
age_egfr:        -0.1165637
uacr:             0.1366452
uacr_missing:     0.1078355
```

### 6.7 HbA1c Model -- Female (sex=1)

R source lines 1818-1958.

#### 10yr_CVD (lines 1819-1841)
```
intercept:       -3.306162
age:              0.7858178
nonhdl:           0.0194438
hdl:             -0.1521964
sbp_low:         -0.2296681
sbp_high:         0.3465777
dm:               0.5366241
smoking:          0.5411682
egfr_low:         0.5931898
egfr_high:        0.0472458
bptreat:          0.3158567
statin:          -0.1535174
bptreat_sbp:     -0.0687752
statin_nonhdl:    0.1054746
age_nonhdl:      -0.0761119
age_hdl:          0.0307469
age_sbp:         -0.0905966
age_dm:          -0.2241857
age_smoking:     -0.080186
age_egfr:        -0.1667286
hba1c_dm:         0.1338348
hba1c_nodm:       0.1622409
hba1c_missing:   -0.0142496
```

#### 10yr_ASCVD (lines 1843-1865)
```
intercept:       -3.838746
age:              0.7111831
nonhdl:           0.106797
hdl:             -0.1425745
sbp_low:         -0.0736824
sbp_high:         0.3480844
dm:               0.5112951
smoking:          0.4880292
egfr_low:         0.4754997
egfr_high:        0.0438132
bptreat:          0.2259093
statin:          -0.0648872
bptreat_sbp:     -0.0437645
statin_nonhdl:    0.0697082
age_nonhdl:      -0.0506382
age_hdl:          0.0327475
age_sbp:         -0.0996442
age_dm:          -0.1924338
age_smoking:     -0.0803539
age_egfr:        -0.1682586
hba1c_dm:         0.1339055
hba1c_nodm:       0.1596461
hba1c_missing:    0.0015678
```

#### 10yr_HF (lines 1867-1886)
```
intercept:       -4.288225
age:              0.8997391
sbp_low:         -0.4422749
sbp_high:         0.3378691
dm:               0.681284
smoking:          0.5886005
bmi_low:         -0.0148657
bmi_high:         0.2958374
egfr_low:         0.73447
egfr_high:        0.05926
bptreat:          0.3543475
bptreat_sbp:     -0.1002139
age_sbp:         -0.0878765
age_dm:          -0.303684
age_smoking:     -0.1178943
age_bmi:         -0.008345
age_egfr:        -0.1912183
hba1c_dm:         0.1856442
hba1c_nodm:       0.1833083
hba1c_missing:   -0.0143112
```

#### 30yr_CVD (lines 1888-1911)
```
intercept:       -1.341059
age:              0.5343493
age_sq:          -0.0952314
nonhdl:           0.0298124
hdl:             -0.1578451
sbp_low:         -0.1504488
sbp_high:         0.3173368
dm:               0.4314738
smoking:          0.3209399
egfr_low:         0.1771435
egfr_high:        0.0582828
bptreat:          0.2888947
statin:          -0.0795886
bptreat_sbp:     -0.0600438
statin_nonhdl:    0.0920598
age_nonhdl:      -0.0696108
age_hdl:          0.0308807
age_sbp:         -0.0954051
age_dm:          -0.2763408
age_smoking:     -0.1623944
age_egfr:        -0.1430514
hba1c_dm:         0.0940543
hba1c_nodm:       0.1116486
hba1c_missing:   -0.0024798
```

#### 30yr_ASCVD (lines 1913-1936)
```
intercept:       -2.011533
age:              0.4555574
age_sq:          -0.0903501
nonhdl:           0.1148321
hdl:             -0.1458754
sbp_low:          0.0089323
sbp_high:         0.3139029
dm:               0.386281
smoking:          0.2714309
egfr_low:         0.0930987
egfr_high:        0.0532216
bptreat:          0.1862181
statin:           0.0106964
bptreat_sbp:     -0.0329713
statin_nonhdl:    0.0583609
age_nonhdl:      -0.0463273
age_hdl:          0.0324717
age_sbp:         -0.1004777
age_dm:          -0.2266944
age_smoking:     -0.1541859
age_egfr:        -0.1286005
hba1c_dm:         0.0875827
hba1c_nodm:       0.1126417
hba1c_missing:    0.0124356
```

#### 30yr_HF (lines 1938-1958)
```
intercept:       -2.193553
age:              0.6210856
age_sq:          -0.1000972
sbp_low:         -0.3773697
sbp_high:         0.295316
dm:               0.5681692
smoking:          0.3449139
bmi_low:          0.0540094
bmi_high:         0.249767
egfr_low:         0.2875781
egfr_high:        0.0692013
bptreat:          0.3334936
bptreat_sbp:     -0.0922339
age_sbp:         -0.0907885
age_dm:          -0.3554646
age_smoking:     -0.2008846
age_bmi:         -0.0079611
age_egfr:        -0.156803
hba1c_dm:         0.1448336
hba1c_nodm:       0.1277838
hba1c_missing:   -0.0022589
```

### 6.8 HbA1c Model -- Male (sex=0)

R source lines 1960-2100.

#### 10yr_CVD (lines 1961-1983)
```
intercept:       -3.040901
age:              0.7699177
nonhdl:           0.0605093
hdl:             -0.0888525
sbp_low:         -0.417713
sbp_high:         0.3288657
dm:               0.4759471
smoking:          0.4385663
egfr_low:         0.5334616
egfr_high:        0.0206431
bptreat:          0.2917524
statin:          -0.1383313
bptreat_sbp:     -0.0482622
statin_nonhdl:    0.1393796
age_nonhdl:      -0.0463501
age_hdl:          0.0205926
age_sbp:         -0.1037717
age_dm:          -0.1737697
age_smoking:     -0.0915839
age_egfr:        -0.1637039
hba1c_dm:         0.13159
hba1c_nodm:       0.1295185
hba1c_missing:   -0.0128373
```

#### 10yr_ASCVD (lines 1985-2007)
```
intercept:       -3.51835
age:              0.7064146
nonhdl:           0.1532267
hdl:             -0.1082166
sbp_low:         -0.2675288
sbp_high:         0.3173809
dm:               0.432604
smoking:          0.3958842
egfr_low:         0.3665014
egfr_high:        0.0250243
bptreat:          0.2061158
statin:          -0.0899988
bptreat_sbp:     -0.0334959
statin_nonhdl:    0.1034168
age_nonhdl:      -0.0255406
age_hdl:          0.0247538
age_sbp:         -0.0917441
age_dm:          -0.1499195
age_smoking:     -0.098089
age_egfr:        -0.1305231
hba1c_dm:         0.1157161
hba1c_nodm:       0.1288303
hba1c_missing:   -0.0010001
```

#### 10yr_HF (lines 2009-2028)
```
intercept:       -3.961954
age:              0.911787
sbp_low:         -0.6568071
sbp_high:         0.3524645
dm:               0.5849752
smoking:          0.5014014
bmi_low:         -0.0512352
bmi_high:         0.365294
egfr_low:         0.6892219
egfr_high:        0.0292377
bptreat:          0.3038296
bptreat_sbp:     -0.0515032
age_sbp:         -0.1262343
age_dm:          -0.2449514
age_smoking:     -0.1392217
age_bmi:          0.0009592
age_egfr:        -0.1917105
hba1c_dm:         0.1652857
hba1c_nodm:       0.1505859
hba1c_missing:   -0.0113444
```

#### 30yr_CVD (lines 2030-2053)
```
intercept:       -1.180767
age:              0.4519873
age_sq:          -0.101624
nonhdl:           0.0700456
hdl:             -0.0968005
sbp_low:         -0.1923527
sbp_high:         0.2827043
dm:               0.3417152
smoking:          0.2105272
egfr_low:         0.1113291
egfr_high:        0.0640135
bptreat:          0.2334248
statin:          -0.0299421
bptreat_sbp:     -0.0393204
statin_nonhdl:    0.1228854
age_nonhdl:      -0.0463737
age_hdl:          0.0184599
age_sbp:         -0.1085744
age_dm:          -0.2208049
age_smoking:     -0.1577978
age_egfr:        -0.1179375
hba1c_dm:         0.0768169
hba1c_nodm:       0.0777295
hba1c_missing:    0.0092204
```

#### 30yr_ASCVD (lines 2055-2078)
```
intercept:       -1.777708
age:              0.3883267
age_sq:          -0.0958114
nonhdl:           0.1613374
hdl:             -0.1144418
sbp_low:         -0.0474338
sbp_high:         0.2691281
dm:               0.2859773
smoking:          0.1759553
egfr_low:        -0.0242898
egfr_high:        0.0644523
bptreat:          0.142874
statin:           0.0115062
bptreat_sbp:     -0.02333
statin_nonhdl:    0.0899664
age_nonhdl:      -0.0275478
age_hdl:          0.022573
age_sbp:         -0.090802
age_dm:          -0.1771894
age_smoking:     -0.1548847
age_egfr:        -0.0732754
hba1c_dm:         0.0591089
hba1c_nodm:       0.0821158
hba1c_missing:    0.0179755
```

#### 30yr_HF (lines 2080-2100)
```
intercept:       -1.974999
age:              0.5703729
age_sq:          -0.1084544
sbp_low:         -0.4471767
sbp_high:         0.2910152
dm:               0.4507242
smoking:          0.259585
bmi_low:          0.0850676
bmi_high:         0.2637222
egfr_low:         0.2454706
egfr_high:        0.0675649
bptreat:          0.2611991
bptreat_sbp:     -0.0408908
age_sbp:         -0.1241051
age_dm:          -0.2849461
age_smoking:     -0.2032308
age_bmi:         -0.0239714
age_egfr:        -0.138301
hba1c_dm:         0.1101184
hba1c_nodm:       0.0949198
hba1c_missing:    0.0084192
```

### 6.9 SDI Model -- Female (sex=1)

R source lines 2381-2521.

#### 10yr_CVD (lines 2382-2404)
```
intercept:       -3.461564
age:              0.7754083
nonhdl:           0.0221756
hdl:             -0.1650828
sbp_low:         -0.2180808
sbp_high:         0.3381188
dm:               0.8624372
smoking:          0.4663953
egfr_low:         0.5919004
egfr_high:        0.0516821
bptreat:          0.3182166
statin:          -0.1460816
bptreat_sbp:     -0.0574455
statin_nonhdl:    0.1302287
age_nonhdl:      -0.083509
age_hdl:          0.0282181
age_sbp:         -0.0952647
age_dm:          -0.2718966
age_smoking:     -0.0641738
age_egfr:        -0.1717026
sdi_term1:        0.1442776
sdi_term2:        0.2421409
sdi_missing:      0.1885076
```

#### 10yr_ASCVD (lines 2406-2428)
```
intercept:       -3.955898
age:              0.7028123
nonhdl:           0.1056078
hdl:             -0.1502263
sbp_low:         -0.0488757
sbp_high:         0.3402681
dm:               0.838022
smoking:          0.4064592
egfr_low:         0.4838394
egfr_high:        0.0480415
bptreat:          0.2270648
statin:          -0.0585626
bptreat_sbp:     -0.0349485
statin_nonhdl:    0.1017299
age_nonhdl:      -0.062389
age_hdl:          0.0285106
age_sbp:         -0.1033711
age_dm:          -0.2477845
age_smoking:     -0.0544326
age_egfr:        -0.1735372
sdi_term1:        0.1473705
sdi_term2:        0.2451878
sdi_missing:      0.1691593
```

#### 10yr_HF (lines 2430-2449)
```
intercept:       -4.409382
age:              0.8819156
sbp_low:         -0.4495491
sbp_high:         0.3457405
dm:               1.02632
smoking:          0.5371646
bmi_low:         -0.0168447
bmi_high:         0.2805126
egfr_low:         0.7315223
egfr_high:        0.0651679
bptreat:          0.3491487
bptreat_sbp:     -0.0890335
age_sbp:         -0.0971028
age_dm:          -0.3528078
age_smoking:     -0.106216
age_bmi:          0.0064998
age_egfr:        -0.1899413
sdi_term1:        0.1343318
sdi_term2:        0.2496522
sdi_missing:      0.1915023
```

#### 30yr_CVD (lines 2451-2474)
```
intercept:       -1.493211
age:              0.5124233
age_sq:          -0.0978159
nonhdl:           0.0322131
hdl:             -0.1717884
sbp_low:         -0.1364536
sbp_high:         0.3074443
dm:               0.6709275
smoking:          0.2897728
egfr_low:         0.1670658
egfr_high:        0.0618439
bptreat:          0.2969806
statin:          -0.0665514
bptreat_sbp:     -0.0458917
statin_nonhdl:    0.1168505
age_nonhdl:      -0.0770419
age_hdl:          0.027634
age_sbp:         -0.0992045
age_dm:          -0.3208137
age_smoking:     -0.134847
age_egfr:        -0.1399842
sdi_term1:        0.1129725
sdi_term2:        0.1975843
sdi_missing:      0.1627381
```

#### 30yr_ASCVD (lines 2476-2499)
```
intercept:       -2.116951
age:              0.4396545
age_sq:          -0.0918489
nonhdl:           0.1132729
hdl:             -0.1544977
sbp_low:          0.036315
sbp_high:         0.3049229
dm:               0.6344794
smoking:          0.234514
egfr_low:         0.0898312
egfr_high:        0.0564502
bptreat:          0.1933487
statin:           0.0220467
bptreat_sbp:     -0.0229229
statin_nonhdl:    0.0903326
age_nonhdl:      -0.0579383
age_hdl:          0.0274011
age_sbp:         -0.1039749
age_dm:          -0.2785102
age_smoking:     -0.1167267
age_egfr:        -0.1269382
sdi_term1:        0.1149139
sdi_term2:        0.1976537
sdi_missing:      0.1391241
```

#### 30yr_HF (lines 2501-2521)
```
intercept:       -2.317899
age:              0.5919097
age_sq:          -0.1023133
sbp_low:         -0.3864727
sbp_high:         0.301876
dm:               0.8162909
smoking:          0.3449647
bmi_low:          0.0574975
bmi_high:         0.2367826
egfr_low:         0.2790347
egfr_high:        0.0742645
bptreat:          0.3352935
bptreat_sbp:     -0.0772532
age_sbp:         -0.0995144
age_dm:          -0.4000423
age_smoking:     -0.1770335
age_bmi:          0.0083046
age_egfr:        -0.149585
sdi_term1:        0.0960646
sdi_term2:        0.1987543
sdi_missing:      0.1562214
```

### 6.10 SDI Model -- Male (sex=0)

R source lines 2523-2663.

#### 10yr_CVD (lines 2524-2546)
```
intercept:       -3.159572
age:              0.7756377
nonhdl:           0.0715325
hdl:             -0.0976775
sbp_low:         -0.5186614
sbp_high:         0.3235653
dm:               0.7722496
smoking:          0.3761129
egfr_low:         0.5180893
egfr_high:        0.0118451
bptreat:          0.2634094
statin:          -0.1455263
bptreat_sbp:     -0.0367013
statin_nonhdl:    0.1617785
age_nonhdl:      -0.0507669
age_hdl:          0.0178356
age_sbp:         -0.1059337
age_dm:          -0.2236755
age_smoking:     -0.0723216
age_egfr:        -0.1548205
sdi_term1:        0.0889119
sdi_term2:        0.291897
sdi_missing:      0.1508151
```

#### 10yr_ASCVD (lines 2548-2570)
```
intercept:       -3.624712
age:              0.7150087
nonhdl:           0.1627339
hdl:             -0.1194988
sbp_low:         -0.363659
sbp_high:         0.3179476
dm:               0.7156422
smoking:          0.3404477
egfr_low:         0.3545754
egfr_high:        0.0157875
bptreat:          0.1786233
statin:          -0.1018269
bptreat_sbp:     -0.028313
statin_nonhdl:    0.1209467
age_nonhdl:      -0.0285806
age_hdl:          0.0247348
age_sbp:         -0.0919494
age_dm:          -0.1981491
age_smoking:     -0.0776891
age_egfr:        -0.1284899
sdi_term1:        0.0728242
sdi_term2:        0.2824453
sdi_missing:      0.1437348
```

#### 10yr_HF (lines 2572-2591)
```
intercept:       -4.058977
age:              0.894179
sbp_low:         -0.7067398
sbp_high:         0.350241
dm:               0.9252453
smoking:          0.4364765
bmi_low:         -0.0866297
bmi_high:         0.3706765
egfr_low:         0.6696768
egfr_high:        0.0237374
bptreat:          0.2688352
bptreat_sbp:     -0.0434892
age_sbp:         -0.1297155
age_dm:          -0.299086
age_smoking:     -0.1079522
age_bmi:          0.0130483
age_egfr:        -0.1797791
sdi_term1:        0.1235632
sdi_term2:        0.3592212
sdi_missing:      0.17924
```

#### 30yr_CVD (lines 2593-2616)
```
intercept:       -1.251031
age:              0.437377
age_sq:          -0.104443
nonhdl:           0.0812573
hdl:             -0.1069199
sbp_low:         -0.2786727
sbp_high:         0.2729256
dm:               0.5279006
smoking:          0.1878949
egfr_low:         0.0866569
egfr_high:        0.0594948
bptreat:          0.2028246
statin:          -0.0308404
bptreat_sbp:     -0.0283679
statin_nonhdl:    0.1439353
age_nonhdl:      -0.0510854
age_hdl:          0.0150236
age_sbp:         -0.1095448
age_dm:          -0.2561109
age_smoking:     -0.1282945
age_egfr:        -0.1011023
sdi_term1:        0.0314626
sdi_term2:        0.2003953
sdi_missing:      0.0927451
```

#### 30yr_ASCVD (lines 2618-2641)
```
intercept:       -1.836632
age:              0.3749788
age_sq:          -0.0990063
nonhdl:           0.1708505
hdl:             -0.1272841
sbp_low:         -0.1275555
sbp_high:         0.2659339
dm:               0.4676531
smoking:          0.1610104
egfr_low:        -0.0465144
egfr_high:        0.0596996
bptreat:          0.1147096
statin:           0.0052906
bptreat_sbp:     -0.0186687
statin_nonhdl:    0.1063151
age_nonhdl:      -0.0307797
age_hdl:          0.0218126
age_sbp:         -0.0898242
age_dm:          -0.210054
age_smoking:     -0.1246327
age_egfr:        -0.0629358
sdi_term1:        0.0199201
sdi_term2:        0.194949
sdi_missing:      0.0863835
```

#### 30yr_HF (lines 2643-2663)
```
intercept:       -2.060187
age:              0.5387527
age_sq:          -0.1090333
sbp_low:         -0.4829094
sbp_high:         0.2843569
dm:               0.6827667
smoking:          0.2406677
bmi_low:          0.0618028
bmi_high:         0.2705615
egfr_low:         0.2255837
egfr_high:        0.0653632
bptreat:          0.2263243
bptreat_sbp:     -0.0316851
age_sbp:         -0.1258716
age_dm:          -0.3243709
age_smoking:     -0.1596172
age_bmi:         -0.0103092
age_egfr:        -0.1204785
sdi_term1:        0.0680528
sdi_term2:        0.2619865
sdi_missing:      0.1151424
```

---

## 7. Input Validation Rules

Validation is performed **after** the log-odds computation and risk conversion.
Out-of-range inputs cause specific output columns to be set to `NaN`.

This matches the R behavior: the equations are computed first, then results are
masked based on input validity.

### 7.1 Validation Table

| Input | Condition | Columns Set to NaN |
|---|---|---|
| `sex` | not in {0, 1} | ALL 6 columns |
| `age` | < 30 or > 79 | ALL 6 columns |
| `age` | > 59 and <= 79 | 30yr_CVD, 30yr_ASCVD, 30yr_HF |
| `tc` | NaN, or < 130, or > 320 | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| `hdl` | NaN, or < 20, or > 100 | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| `sbp` | NaN, or < 90, or > 200 | ALL 6 columns |
| `dm` | not in {0, 1} | ALL 6 columns |
| `smoking` | not in {0, 1} | ALL 6 columns |
| `egfr` | NaN, or <= 0 | ALL 6 columns |
| `bptreat` | not in {0, 1} | ALL 6 columns |
| `statin` | not in {0, 1} | 10yr_CVD, 10yr_ASCVD, 30yr_CVD, 30yr_ASCVD |
| `bmi` | NaN, or < 18.5, or >= 40 | 10yr_HF, 30yr_HF |
| `uacr` | not NaN AND < 0 | ALL 6 columns (uacr + full models) |
| `hba1c` | not NaN AND <= 0 | ALL 6 columns (hba1c + full models) |
| `sdi` | not numeric, or not in {NA, 1..10} | ALL 6 columns (sdi + full models) |

**Important**: When `uacr`, `hba1c`, or `sdi` are NaN, this is **not** invalid --
the missing coefficient is used instead. Only explicitly out-of-range non-NaN
values trigger NaN masking.

### 7.2 Note on BMI Upper Bound

The R code uses `bmi >= 40` (strict inequality at 40) meaning `bmi = 39.9` is
valid but `bmi = 40.0` is not. The valid range is `[18.5, 40.0)`.

---

## 8. Equation Engine Design (`equations.py`)

### 8.1 Coefficient Loading

Coefficients are loaded from YAML files at module import time and cached in a
module-level dictionary:

```python
_coefficients: dict[str, dict] = {}  # key: "{model}_{sex}" -> parsed YAML

def load_coefficients() -> None:
    """Load all 10 YAML files from the coefficients/ directory."""
    ...

def get_coefficients(model: str, sex: int) -> dict:
    """Return coefficient dict for model ('base'|'full'|...) and sex (0|1)."""
    sex_label = "female" if sex == 1 else "male"
    return _coefficients[f"{model}_{sex_label}"]
```

### 8.2 Log-Odds Computation

A single function computes the log-odds for one outcome:

```python
def compute_logor(
    coeffs: dict,              # coefficients for one outcome
    outcome_type: str,         # 'cvd_ascvd_10yr', 'cvd_ascvd_30yr', 'hf_10yr', 'hf_30yr'
    age_std, nonhdl_std, hdl_std, sbp_low, sbp_high,
    dm, smoking, bmi_low, bmi_high, egfr_low, egfr_high,
    bptreat, statin,
    # Optional add-on pre-computed terms:
    uacr_term=None, hba1c_term=None, sdi_term=None,
) -> np.ndarray:
```

### 8.3 Risk Conversion

```python
def logor_to_risk(logor: np.ndarray) -> np.ndarray:
    """Convert log-odds to risk percent: 100 * exp(x) / (1 + exp(x))"""
    return 100.0 * np.exp(logor) / (1.0 + np.exp(logor))
```

This is equivalent to `100.0 / (1.0 + np.exp(-logor))` but should use the form
matching the R code for clarity.

---

## 9. Test Vectors

The following examples are from the R vignette and package documentation. These
serve as primary validation targets. Expected values should be generated by
running the R code and recording the output.

### 9.1 prevent_base Examples

```
Example 1: sex=1, age=45, tc=200, hdl=60, sbp=120, dm=1, smoking=0, bmi=25, egfr=95, bptreat=0, statin=0
Expected: All 6 outputs should be numeric (age 30-59).

Example 2: sex=0, age=75, tc=250, hdl=90, sbp=130, dm=0, smoking=1, bmi=30, egfr=105, bptreat=1, statin=1
Expected: 10yr outputs numeric, 30yr outputs = NaN (age > 59).

Example 3: sex=1, age=39, tc=190, hdl=50, sbp=110, dm=0, smoking=0, bmi=NA, egfr=120, bptreat=0, statin=0
Expected: CVD/ASCVD outputs numeric, HF outputs = NaN (BMI missing).

Example 4: sex=0, age=58, tc=230, hdl=NA, sbp=150, dm=0, smoking=0, bmi=35, egfr=45, bptreat=1, statin=NA
Expected: HF outputs numeric, CVD/ASCVD outputs = NaN (HDL and statin missing).
```

### 9.2 prevent_uacr Example

```
sex=0, age=75, tc=240, hdl=90, sbp=130, dm=0, smoking=0, bmi=30, egfr=105, bptreat=1, statin=1, uacr=10
Expected: 10yr outputs numeric, 30yr outputs = NaN (age > 59).
```

### 9.3 prevent_hba1c Example

```
sex=1, age=39, tc=190, hdl=50, sbp=110, dm=1, smoking=0, bmi=NA, egfr=120, bptreat=0, statin=0, hba1c=8
Expected: CVD/ASCVD outputs numeric, HF outputs = NaN (BMI missing).
```

### 9.4 prevent_sdi Example

```
sex=0, age=58, tc=267, hdl=NA, sbp=150, dm=0, smoking=0, bmi=35, egfr=45, bptreat=1, statin=NA, sdi=8
Expected: HF outputs numeric, CVD/ASCVD outputs = NaN (HDL/statin missing).
```

### 9.5 prevent_full Vectorized Example

```python
# DataFrame input
data = {
    'sex':     [1,   0,   1,   0],
    'age':     [45,  75,  39,  58],
    'tc':      [200, 240, 190, 267],
    'hdl':     [60,  90,  50,  NaN],
    'sbp':     [120, 130, 110, 150],
    'dm':      [1,   0,   1,   0],
    'smoking': [1,   0,   0,   0],
    'bmi':     [25,  30,  NaN, 35],
    'egfr':    [95,  105, 120, 45],
    'bptreat': [0,   1,   0,   1],
    'statin':  [0,   1,   0,   NaN],
    'uacr':    [150, 10,  500, 45],
    'hba1c':   [8.5, 4,   6,   10.5],
    'sdi':     [10,  3,   8,   5],
}
```

Expected behavior:
- Row 0 (age=45): all 6 outputs numeric
- Row 1 (age=75): 10yr numeric, 30yr = NaN
- Row 2 (bmi=NaN): CVD/ASCVD numeric, HF = NaN
- Row 3 (hdl=NaN, statin=NaN): HF numeric, CVD/ASCVD = NaN

**The exact numeric values must be generated by running the R package and
recorded in test data CSV files in `tests/data/`.**

---

## 10. Implementation Notes

### 10.1 NumPy NaN Handling

- Use `np.nan` for missing values throughout
- Use `np.where(np.isnan(x), missing_coeff, computed_term)` for optional
  variable add-on terms
- Validation masks use boolean arrays: `mask = np.isnan(tc) | (tc < 130) | (tc > 320)`

### 10.2 Sex-Based Dispatch

Since female and male coefficient sets are completely independent, the engine
should:
1. Separate inputs into female/male groups by `sex` value
2. Compute each group with its own coefficient set
3. Merge results back in original order

For vectorized inputs with mixed sexes:
```python
female_mask = sex == 1
male_mask = sex == 0
# compute separately, then combine
result[female_mask] = compute_for_female(...)
result[male_mask] = compute_for_male(...)
```

### 10.3 File Size Guideline

Per coding guidelines, no file should exceed 200 lines. The YAML files will be
the largest artifacts. Python files should be kept modular:
- `helpers.py`: ~30 lines
- `validation.py`: ~80 lines
- `equations.py`: ~150 lines
- `api.py`: ~120 lines

---

## 11. References

- Khan et al. (2024). *Circulation*, 149(6), 430-449.
  https://doi.org/10.1161/CIRCULATIONAHA.123.067626
- Khan et al. (2023). *Circulation*, 148(24), 1982-2004.
  https://doi.org/10.1161/CIR.0000000000001191
- Inker et al. (2021). *NEJM*, 385(19), 1737-1749.
  https://doi.org/10.1056/NEJMoa2102953
- R package source: `references/AHAprevent/R/AHA_prevent_equations.R`
  (v1.0.0, GPL-3, Northwestern University Feinberg School of Medicine)
