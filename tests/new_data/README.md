# License-Clean Ground-Truth Test Data

## Provenance

- **Inputs**: seeded-random patient profiles produced by
  [scripts/generate_test_data.R](../../scripts/generate_test_data.R).
  Each input column is sampled independently from documented
  adult-population ranges (see "Coverage" below); a small number of
  rows per CSV are then mutated post-hoc to inject specific
  partial-NaN triggers. Seeds are fixed integers, so anyone can re-run
  the script and audit that no values are copied from
  [tests/data/](../data/), the upstream R vignette, or any artifact
  under [references/](../../references/).
- **Outputs**: numerical results from running the upstream
  `AHAprevent` R package
  ([`AHA-DS-Analytics/PREVENT`](https://github.com/AHA-DS-Analytics/PREVENT))
  as a black-box oracle on those inputs. Numerical outputs are facts,
  not derivative work, so this dataset is unconstrained by the GPL-3
  licence on the upstream R package.
- **Why a parallel directory** (rather than replacing
  [tests/data/](../data/)): the existing CSVs are derived from the
  GPL-3 R vignette HTML and are kept untouched for the current
  Python package. This new dataset will serve a future clean-room
  rewrite.

## Files

| File | Rows | Purpose |
|---|---|---|
| `test_data_base.csv`  | 5  | base model parity (no addons) |
| `test_data_uacr.csv`  | 5  | UACR-addon parity |
| `test_data_hba1c.csv` | 5  | HbA1c-addon parity |
| `test_data_sdi.csv`   | 5  | SDI-addon parity |
| `test_data_full.csv`  | 10 | full model (all 3 addons) parity |
| `MANIFEST.json`      | –  | pinned upstream SHA, AHAprevent package version, per-CSV SHA256 |

Each CSV has all input columns followed by six output columns
(`prevent_<variant>_{10,30}yr_{CVD,ASCVD,HF}`). Empty cell = NaN
(matching the upstream R package's missing-value handling).

## Coverage

Every CSV mixes fully-valid patients (varied risk profiles, both
sexes, three age bands inside 30–79) with partial-NaN cases that
exercise specific masking rules from
[pyahaprevent/validation.py](../../pyahaprevent/validation.py). The
audited rules and the rows that trigger them are:

| Rule | Trigger | Output NaN pattern |
|---|---|---|
| 3 | `60 ≤ age ≤ 79` | 30yr columns NaN |
| 4 | `tc` out of `[130, 320]` (or NaN) | CVD + ASCVD NaN |
| 5 | `hdl` out of `[20, 100]` (or NaN) | CVD + ASCVD NaN |
| 11 | `statin` not in `{0, 1}` | CVD + ASCVD NaN |
| 12 | `bmi` out of `[18.5, 40)` (or NaN) | HF NaN |
| 13–15 | `uacr`/`hba1c`/`sdi` NaN (addon variants) | None — uses missing-coefficient branch |

See
[specs/04-add-license-clean-ground-truth-test-data.md §3](../../specs/04-add-license-clean-ground-truth-test-data.md)
for the full row-by-row table.

Plausibility ranges for fully-valid rows: SBP 110–160, TC 150–280,
HDL 35–75, BMI 22–35, eGFR 60–110, UACR 5–60, HbA1c 5.0–7.5, SDI
1–10.

## Reproducibility

The generator is
[scripts/generate_test_data.R](../../scripts/generate_test_data.R).
Inputs are seeded-random and deterministic; outputs are deterministic
given the pinned upstream commit. The manifest contains no
timestamps, so re-running the generator on the same pinned SHA
produces bit-identical CSVs **and** a bit-identical `MANIFEST.json`.

### Drift-check recipe

Requires read access to the (private) upstream repo at
`AHA-DS-Analytics/PREVENT`.

```sh
# 1. Refresh the pinned upstream commit (idempotent).
rm -rf /tmp/aha_prevent_upstream
git clone https://github.com/AHA-DS-Analytics/PREVENT.git \
  /tmp/aha_prevent_upstream
git -C /tmp/aha_prevent_upstream \
  checkout f2d830a48be83f030f2221e3e12404c16ba4b8ef
R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz

# 2. Re-run the generator.
Rscript scripts/generate_test_data.R

# 3. Diff.
git diff tests/new_data/
```

- **Empty diff** = reproducible. All good.
- **Non-empty diff under the same pinned SHA** = a bug to investigate
  (R install corruption, helper-package mismatch, etc.).
- **Non-empty diff after deliberately bumping the pinned SHA** =
  expected upstream change. Review row-by-row, then update the pinned
  SHA in [scripts/generate_test_data.R](../../scripts/generate_test_data.R)
  and commit the new CSVs as a deliberate dataset bump.

## Follow-up

A scheduled CI job that runs the drift-check recipe monthly against
upstream `main` is tracked in
[demetra-health/pyAHAPrevent#1](https://github.com/demetra-health/pyAHAPrevent/issues/1).
