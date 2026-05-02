# Ground-Truth Test Data

## Provenance

Expected output values were extracted verbatim from the compiled R vignette:

- **Source file**: `references/AHAprevent/inst/doc/AHAprevent.html`
- **Source package**: `AHAprevent` v1.0.0 (Khan et al., 2024)
- **Generation method**: knitr rendering of R examples in `vignettes/AHAprevent.Rmd`

## Files

| File | Rows | Source (HTML lines) |
|------|------|---------------------|
| `vignette_base.csv`  | 1 | 475-480 |
| `vignette_uacr.csv`  | 1 | 483-488 |
| `vignette_hba1c.csv` | 1 | 492-497 |
| `vignette_sdi.csv`   | 1 | 501-506 |
| `vignette_full.csv`  | 4 | 508-539 |

Each CSV contains all input columns for the model followed by the six expected
output columns.

## Conventions

- **Empty cells represent `NaN`** (both for inputs and expected outputs). This
  matches the R package's handling of missing values.
- **Precision**: 6 decimal places (R default `print` precision).
- **Test tolerance**: `rtol=1e-4` (safely covers any floating-point reordering
  differences while still providing ~5 decimal-digit verification).

## Regeneration

To regenerate or extend this data with more patients:

1. Install the R package from `references/AHAprevent/`:
   ```R
   install.packages("references/AHAprevent", repos = NULL, type = "source")
   library(AHAprevent)
   ```
2. Run calls and `write.csv()` the results with desired precision. Make sure to
   produce CSVs matching the existing column order so tests can load them
   uniformly.
