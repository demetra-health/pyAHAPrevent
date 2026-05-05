# Spec 04: License-Clean Ground-Truth Test Data

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` (recommended) or
> `superpowers:executing-plans` to implement this spec task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Branch:** `test/add-license-clean-ground-truth-test-data`

**Goal:** Generate a license-clean ground-truth dataset (synthetic
patient inputs + numerical outputs from the upstream R package) so a
future clean-room Python rewrite can verify itself without depending on
GPL-3 artifacts in this repository.

**Architecture:** Run the upstream `AHAprevent` R package
(`AHA-DS-Analytics/PREVENT` on GitHub) as a black-box oracle on
synthetic patient inputs we author from scratch. Outputs are numerical
facts, not derivative work. Inputs and outputs land at `tests/new_data/`
in the same column schema as the existing `tests/data/`.

**Tech Stack:** R 4.5+, R packages `AHAprevent` (upstream, pinned),
`jsonlite`, `digest`. No Python source changes.

---

## 1. Pinning & licence-clean conditions

- **Pinned upstream commit SHA:** `f2d830a48be83f030f2221e3e12404c16ba4b8ef`
  (current `HEAD` of `AHA-DS-Analytics/PREVENT`, fetched read-only).
- **No copy** of code, comments, or vignette text from this repository's
  `references/AHAprevent/` or the existing `tests/data/` CSVs. All
  patient inputs are authored fresh.
- **Outputs only.** The R package is invoked as an opaque oracle; only
  its numerical return values are recorded.

---

## 2. File structure

| File | Action | Purpose |
|---|---|---|
| `scripts/regenerate_vignette_csvs.R` | Create | Sole generator: defines synthetic inputs, calls R `prevent_*()` functions, writes CSVs + manifest |
| `tests/new_data/vignette_base.csv`  | Generated | 5 rows |
| `tests/new_data/vignette_uacr.csv`  | Generated | 5 rows |
| `tests/new_data/vignette_hba1c.csv` | Generated | 5 rows |
| `tests/new_data/vignette_sdi.csv`   | Generated | 5 rows |
| `tests/new_data/vignette_full.csv`  | Generated | 10 rows |
| `tests/new_data/MANIFEST.json`      | Generated | Records pinned SHA, R + package versions, per-CSV row counts and SHA256 |
| `tests/new_data/README.md`          | Create | Provenance, schema, coverage, drift-detection recipe |

Untouched: `tests/data/` (existing CSVs), all `tests/test_*.py`,
`tests/vignette_utils.py`, `pyahaprevent/` source, all other specs.

---

## 3. Patient input plan (30 rows)

Every CSV mixes fully-valid patients with partial-NaN cases that
exercise specific masking rules audited in
[pyahaprevent/validation.py](../pyahaprevent/validation.py). Each
partial-NaN row deviates in a **single** input only, so any resulting
NaN pattern is attributable. Both sexes appear in every CSV. Three age
bands appear across the dataset (~40s, ~50s, ~60s/70s).

Plausibility ranges for fully-valid rows: SBP 110–160, TC 150–280,
HDL 35–75, BMI 22–35, eGFR 60–110, UACR 5–60, HbA1c 5.0–7.5, SDI 1–10.

### 3.1 `vignette_base.csv` (5 rows)

| row | purpose | sex | age | tc | hdl | sbp | dm | smoking | bmi | egfr | bptreat | statin | expected NaN pattern |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | valid F mid low-risk     | 1 | 45 | 180 | 60 | 118 | 0 | 0 | 24 | 95 | 0 | 0 | none |
| 2 | valid M older higher-risk | 0 | 58 | 240 | 42 | 142 | 1 | 1 | 30 | 75 | 1 | 1 | none |
| 3 | rule 3: age band → 30yr NaN | 0 | 65 | 200 | 50 | 130 | 0 | 0 | 27 | 85 | 0 | 0 | 30yr_* NaN |
| 4 | rule 5: HDL NaN → CVD/ASCVD NaN | 1 | 50 | 195 | NA | 122 | 0 | 0 | 25 | 90 | 0 | 0 | *_CVD, *_ASCVD NaN |
| 5 | rule 12: BMI NaN → HF NaN | 1 | 47 | 210 | 55 | 125 | 1 | 0 | NA | 95 | 0 | 0 | *_HF NaN |

### 3.2 `vignette_uacr.csv` (5 rows)

Base columns + `uacr`.

| row | purpose | sex | age | uacr | other deviations | expected NaN |
|---|---|---|---|---|---|---|
| 1 | valid F low UACR  | 1 | 42 | 8  | – | none |
| 2 | rule 3 (age 60): M high UACR | 0 | 60 | 45 | – | 30yr_* NaN |
| 3 | rule 13 missing-coef path: UACR NaN | 1 | 50 | NA | – | none (uses missing-coef branch) |
| 4 | rule 3: age 70 → 30yr NaN | 0 | 70 | 12 | – | 30yr_* NaN |
| 5 | rule 12: BMI NaN → HF NaN | 1 | 55 | 20 | bmi=NA | *_HF NaN |

### 3.3 `vignette_hba1c.csv` (5 rows)

Base columns + `hba1c`.

| row | purpose | sex | age | hba1c | other deviations | expected NaN |
|---|---|---|---|---|---|---|
| 1 | valid F | 1 | 40 | 5.4 | – | none |
| 2 | rule 3 (age 62): M diabetic | 0 | 62 | 6.8 | dm=1, smoking=1, bptreat=1, statin=1 | 30yr_* NaN |
| 3 | rule 14 missing-coef path: HbA1c NaN | 1 | 48 | NA | – | none |
| 4 | rule 4: TC NaN → CVD/ASCVD NaN | 0 | 55 | 5.7 | tc=NA | *_CVD, *_ASCVD NaN |
| 5 | rule 11: statin NaN → CVD/ASCVD NaN | 1 | 52 | 5.5 | statin=NA | *_CVD, *_ASCVD NaN |

### 3.4 `vignette_sdi.csv` (5 rows)

Base columns + `sdi`.

| row | purpose | sex | age | sdi | other deviations | expected NaN |
|---|---|---|---|---|---|---|
| 1 | valid F low SDI  | 1 | 41 | 2  | – | none |
| 2 | rule 3 (age 60): M high SDI | 0 | 60 | 8  | smoking=1, bptreat=1 | 30yr_* NaN |
| 3 | rule 15 missing-coef path: SDI NaN | 1 | 50 | NA | – | none |
| 4 | rule 5: HDL NaN → CVD/ASCVD NaN | 0 | 55 | 5  | hdl=NA | *_CVD, *_ASCVD NaN |
| 5 | rule 3: age 60 → 30yr NaN | 1 | 60 | 4  | – | 30yr_* NaN |

### 3.5 `vignette_full.csv` (10 rows)

Base columns + `uacr`, `hba1c`, `sdi`.

| row | purpose | sex | age | partial-NaN trigger | expected NaN |
|---|---|---|---|---|---|
| 1  | valid F young low-risk | 1 | 38 | – | none |
| 2  | valid M young low-risk | 0 | 42 | – | none |
| 3  | valid F mid mod-risk   | 1 | 55 | – | none |
| 4  | valid M older high-risk | 0 | 58 | – | none |
| 5  | all 3 addons NaN (rules 13+14+15 paths) | 1 | 50 | uacr=hba1c=sdi=NA | none |
| 6  | rule 5: HDL NaN | 1 | 48 | hdl=NA | *_CVD, *_ASCVD NaN |
| 7  | rule 4: TC NaN  | 0 | 53 | tc=NA | *_CVD, *_ASCVD NaN |
| 8  | rule 12: BMI NaN | 1 | 45 | bmi=NA | *_HF NaN |
| 9  | rule 11: statin NaN | 0 | 50 | statin=NA | *_CVD, *_ASCVD NaN |
| 10 | rule 3: age 72 | 0 | 72 | – | 30yr_* NaN |

The exact `expected NaN pattern` column above is *informational* only:
the R package is the oracle. If R disagrees with our prediction, the R
output wins and we update the README to reflect what we observed.

---

## 4. CSV schema

Identical to existing `tests/data/` CSVs so a future loader can reuse
[tests/vignette_utils.py](../tests/vignette_utils.py)'s column contract:

- Inputs (in order): `sex, age, tc, hdl, sbp, dm, smoking, bmi, egfr,
  bptreat, statin` plus `uacr` / `hba1c` / `sdi` for relevant variants.
- Outputs (in order): `prevent_<variant>_10yr_CVD`, `..._10yr_ASCVD`,
  `..._10yr_HF`, `..._30yr_CVD`, `..._30yr_ASCVD`, `..._30yr_HF`.
- Empty cell encoding: empty string (`na = ""` in `write.csv`).
- Numeric precision: `options(digits = 15)` — `rtol=1e-4` test
  tolerance covers any rounding noise.

---

## 5. Manifest

`tests/new_data/MANIFEST.json` — committed with the CSVs.

```json
{
  "upstream_repo": "AHA-DS-Analytics/PREVENT",
  "upstream_commit_sha": "f2d830a48be83f030f2221e3e12404c16ba4b8ef",
  "package_version": "<filled by script>",
  "r_version": "<filled by script>",
  "files": {
    "vignette_base.csv":  { "rows": 5,  "sha256": "<filled>" },
    "vignette_uacr.csv":  { "rows": 5,  "sha256": "<filled>" },
    "vignette_hba1c.csv": { "rows": 5,  "sha256": "<filled>" },
    "vignette_sdi.csv":   { "rows": 5,  "sha256": "<filled>" },
    "vignette_full.csv":  { "rows": 10, "sha256": "<filled>" }
  }
}
```

**No timestamp field.** Generation time comes from `git log`. This keeps
the manifest fully reproducible: rerunning the generator with the same
pinned SHA produces a bit-identical manifest, so `git diff` after
re-run is empty.

---

## 6. Drift detection

Drift = upstream R math changes silently while we still cite the same
SHA. Defenses:

1. **Pinned commit SHA** in script header and manifest.
2. **Per-CSV SHA256** in manifest. Re-running the generator regenerates
   the manifest; any unintended numerical change shows up as a
   non-empty `git diff`.
3. **Recipe** (in `tests/new_data/README.md`):
   ```
   Rscript -e 'remotes::install_github("AHA-DS-Analytics/PREVENT", \
     ref = "f2d830a48be83f030f2221e3e12404c16ba4b8ef")'
   Rscript scripts/regenerate_vignette_csvs.R
   git diff tests/new_data/
   ```
   Empty diff = reproducible. Non-empty under the same pinned SHA = bug
   to investigate. Non-empty after deliberately bumping the SHA =
   expected upstream change to review row-by-row.

---

## 7. Out of scope

A scheduled CI job that re-runs the recipe monthly against upstream
`main` and opens an issue on diff. This is the natural follow-up but
its own piece of work; Task 9 of this spec opens a GitHub issue
capturing the design.

---

## 8. Implementation tasks

### Task 1: Create the branch

**Files:** none

- [ ] **Step 1.1: Confirm clean working tree (the `.DS_Store` change is unrelated noise — leave it).**

  Run: `git status --short`
  Expected output (or similar):
  ```
   M references/AHAprevent/.DS_Store
  ```

- [ ] **Step 1.2: Create and switch to the branch.**

  Run: `git checkout -b test/add-license-clean-ground-truth-test-data`
  Expected output:
  ```
  Switched to a new branch 'test/add-license-clean-ground-truth-test-data'
  ```

---

### Task 2: Install the upstream R package at the pinned SHA

**Files:** none (system-wide R library install)

**Note on install mechanism.** The upstream repo
`AHA-DS-Analytics/PREVENT` is a **private** GitHub repo and its layout
is **non-standard**: it does not have a `DESCRIPTION` at the repo root.
Instead the R package is shipped as a pre-built source tarball at
`R/AHAprevent_1.0.0.tar.gz`. As a result, `remotes::install_github`
does not work; we install from a local clone of the repo at the pinned
SHA. Reproducibility requires read access to the private upstream repo
(the user / future CI must have a token with that access).

- [ ] **Step 2.1: Ensure helper packages are installed.**

  Run:
  ```
  Rscript -e 'pkgs <- c("jsonlite", "digest"); to_install <- pkgs[!vapply(pkgs, function(p) requireNamespace(p, quietly = TRUE), logical(1))]; if (length(to_install) > 0) install.packages(to_install, repos = "https://cloud.r-project.org")'
  ```
  Expected: silent, or `* DONE` lines on first install.

- [ ] **Step 2.2: Clone the upstream repo to a temp directory and check out the pinned SHA.**

  Run:
  ```
  rm -rf /tmp/aha_prevent_upstream && \
    git clone https://github.com/AHA-DS-Analytics/PREVENT.git /tmp/aha_prevent_upstream && \
    git -C /tmp/aha_prevent_upstream checkout f2d830a48be83f030f2221e3e12404c16ba4b8ef
  ```
  Expected: clone succeeds (uses the user's credential helper / PAT for
  the private repo); checkout prints `HEAD is now at f2d830a ...`.

- [ ] **Step 2.3: Install the tarball.**

  Run:
  ```
  R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz
  ```
  Expected output ends with `* DONE (AHAprevent)`.

- [ ] **Step 2.4: Confirm install + version.**

  Run:
  ```
  Rscript -e 'cat("AHAprevent", as.character(packageVersion("AHAprevent")), "\n")'
  ```
  Expected: prints `AHAprevent 1.0.0` (note the version for the manifest cross-check).

---

### Task 3: Write `scripts/regenerate_vignette_csvs.R`

**Files:** Create `scripts/regenerate_vignette_csvs.R`

- [ ] **Step 3.1: Create the directory if it doesn't exist.**

  Run: `ls scripts/` (should already exist with `extract_r_coefficients.py` and helpers — confirm).

- [ ] **Step 3.2: Write the script with the full content below.**

  ```r
  #!/usr/bin/env Rscript
  # Regenerate license-clean ground-truth CSVs in tests/new_data/.
  #
  # Strategy: run the upstream AHAprevent R package as a black-box oracle
  # on synthetic patient inputs we authored from scratch. Numerical
  # outputs are facts, not derivative work.
  #
  # Pinned upstream commit (AHA-DS-Analytics/PREVENT, private repo):
  PINNED_SHA <- "f2d830a48be83f030f2221e3e12404c16ba4b8ef"
  #
  # One-time install (requires read access to the private upstream repo;
  # the upstream's non-standard layout means we install the shipped
  # tarball rather than using remotes::install_github):
  #   git clone https://github.com/AHA-DS-Analytics/PREVENT.git /tmp/aha_prevent_upstream
  #   git -C /tmp/aha_prevent_upstream checkout f2d830a48be83f030f2221e3e12404c16ba4b8ef
  #   R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz
  # Run:
  #   Rscript scripts/regenerate_vignette_csvs.R

  OUT_DIR <- file.path("tests", "new_data")

  # --- Sanity checks --------------------------------------------------------

  if (!"AHAprevent" %in% rownames(installed.packages())) {
    stop(
      "AHAprevent R package not installed. Install with:\n",
      "  git clone https://github.com/AHA-DS-Analytics/PREVENT.git ",
      "/tmp/aha_prevent_upstream\n",
      "  git -C /tmp/aha_prevent_upstream checkout ", PINNED_SHA, "\n",
      "  R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz\n",
      call. = FALSE
    )
  }
  for (pkg in c("jsonlite", "digest")) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop("Required helper package missing: ", pkg, call. = FALSE)
    }
  }
  suppressPackageStartupMessages(library(AHAprevent))

  options(digits = 15, scipen = 99)
  dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

  # --- Synthetic patient inputs --------------------------------------------
  # All values authored fresh for this project; not copied from references/
  # or existing tests/data/. Row purposes documented inline. NA cells are
  # intentional partial-NaN triggers (see specs/04 §3 for the full table).

  # vignette_base.csv (5 rows)
  base_inputs <- data.frame(
    # row 1: valid F mid low-risk
    # row 2: valid M older higher-risk
    # row 3: rule 3 -- age 65 -> 30yr NaN
    # row 4: rule 5 -- HDL NA -> CVD/ASCVD NaN
    # row 5: rule 12 -- BMI NA -> HF NaN
    sex     = c(1,   0,   0,   1,   1),
    age     = c(45,  58,  65,  50,  47),
    tc      = c(180, 240, 200, 195, 210),
    hdl     = c(60,  42,  50,  NA,  55),
    sbp     = c(118, 142, 130, 122, 125),
    dm      = c(0,   1,   0,   0,   1),
    smoking = c(0,   1,   0,   0,   0),
    bmi     = c(24,  30,  27,  25,  NA),
    egfr    = c(95,  75,  85,  90,  95),
    bptreat = c(0,   1,   0,   0,   0),
    statin  = c(0,   1,   0,   0,   0)
  )

  # vignette_uacr.csv (5 rows)
  uacr_inputs <- data.frame(
    # row 1: valid F low UACR
    # row 2: valid M high UACR
    # row 3: rule 13 missing-coef path -- UACR NA
    # row 4: rule 3 -- age 70 -> 30yr NaN
    # row 5: rule 12 -- BMI NA -> HF NaN
    sex     = c(1,   0,   1,   0,   1),
    age     = c(42,  60,  50,  70,  55),
    tc      = c(190, 230, 200, 210, 220),
    hdl     = c(58,  44,  55,  48,  52),
    sbp     = c(120, 140, 125, 135, 130),
    dm      = c(0,   1,   0,   0,   1),
    smoking = c(0,   1,   0,   0,   0),
    bmi     = c(23,  29,  26,  28,  NA),
    egfr    = c(95,  78,  92,  72,  85),
    bptreat = c(0,   1,   0,   1,   0),
    statin  = c(0,   1,   0,   0,   0),
    uacr    = c(8,   45,  NA,  12,  20)
  )

  # vignette_hba1c.csv (5 rows)
  hba1c_inputs <- data.frame(
    # row 1: valid F
    # row 2: valid M diabetic
    # row 3: rule 14 missing-coef path -- HbA1c NA
    # row 4: rule 4 -- TC NA -> CVD/ASCVD NaN
    # row 5: rule 11 -- statin NA -> CVD/ASCVD NaN
    sex     = c(1,   0,   1,   0,   1),
    age     = c(40,  62,  48,  55,  52),
    tc      = c(185, 235, 205, NA,  215),
    hdl     = c(62,  40,  56,  46,  54),
    sbp     = c(115, 145, 124, 132, 128),
    dm      = c(0,   1,   0,   0,   0),
    smoking = c(0,   1,   0,   0,   0),
    bmi     = c(22,  31,  26,  28,  27),
    egfr    = c(98,  72,  90,  82,  88),
    bptreat = c(0,   1,   0,   0,   0),
    statin  = c(0,   1,   0,   0,   NA),
    hba1c   = c(5.4, 6.8, NA,  5.7, 5.5)
  )

  # vignette_sdi.csv (5 rows)
  sdi_inputs <- data.frame(
    # row 1: valid F low SDI
    # row 2: valid M high SDI
    # row 3: rule 15 missing-coef path -- SDI NA
    # row 4: rule 5 -- HDL NA -> CVD/ASCVD NaN
    # row 5: rule 3 -- age 60 -> 30yr NaN
    sex     = c(1,   0,   1,   0,   1),
    age     = c(41,  60,  50,  55,  60),
    tc      = c(195, 250, 205, 215, 200),
    hdl     = c(60,  42,  56,  NA,  58),
    sbp     = c(118, 148, 126, 134, 130),
    dm      = c(0,   1,   0,   0,   0),
    smoking = c(0,   1,   0,   0,   0),
    bmi     = c(24,  30,  26,  28,  27),
    egfr    = c(96,  76,  92,  84,  88),
    bptreat = c(0,   1,   0,   0,   0),
    statin  = c(0,   1,   0,   0,   0),
    sdi     = c(2,   8,   NA,  5,   4)
  )

  # vignette_full.csv (10 rows)
  full_inputs <- data.frame(
    # row 1: valid F young low-risk
    # row 2: valid M young low-risk
    # row 3: valid F mid mod-risk
    # row 4: valid M older high-risk (age <60 to avoid rule 3)
    # row 5: all 3 addons NA (rules 13+14+15 missing-coef paths)
    # row 6: rule 5 -- HDL NA -> CVD/ASCVD NaN
    # row 7: rule 4 -- TC NA -> CVD/ASCVD NaN
    # row 8: rule 12 -- BMI NA -> HF NaN
    # row 9: rule 11 -- statin NA -> CVD/ASCVD NaN
    # row 10: rule 3 -- age 72 -> 30yr NaN
    sex     = c(1,   0,   1,   0,   1,    1,   0,   1,   0,   0),
    age     = c(38,  42,  55,  58,  50,   48,  53,  45,  50,  72),
    tc      = c(175, 195, 215, 250, 200,  205, NA,  210, 220, 230),
    hdl     = c(62,  55,  50,  40,  55,   NA,  48,  52,  45,  46),
    sbp     = c(115, 122, 130, 145, 125,  124, 132, 120, 135, 138),
    dm      = c(0,   0,   0,   1,   0,    0,   0,   0,   1,   0),
    smoking = c(0,   0,   0,   1,   0,    0,   0,   0,   0,   0),
    bmi     = c(22,  25,  27,  31,  26,   28,  29,  NA,  30,  28),
    egfr    = c(102, 96,  88,  72,  90,   85,  82,  92,  78,  70),
    bptreat = c(0,   0,   0,   1,   0,    0,   0,   0,   0,   1),
    statin  = c(0,   0,   0,   1,   0,    0,   0,   0,   NA,  0),
    uacr    = c(6,   9,   18,  35,  NA,   12,  22,  14,  16,  28),
    hba1c   = c(5.2, 5.5, 6.0, 7.0, NA,   5.8, 6.2, 5.6, 5.9, 6.5),
    sdi     = c(2,   3,   5,   8,   NA,   4,   6,   3,   5,   7)
  )

  # --- Generate outputs ----------------------------------------------------

  generate_csv <- function(inputs, fn, outfile) {
    outputs  <- do.call(fn, as.list(inputs))
    combined <- cbind(inputs, outputs)
    out_path <- file.path(OUT_DIR, outfile)
    write.csv(combined, out_path, row.names = FALSE, na = "")
    message(sprintf("wrote %-30s (%2d rows)", out_path, nrow(combined)))
    out_path
  }

  base_path  <- generate_csv(base_inputs,  prevent_base,  "vignette_base.csv")
  uacr_path  <- generate_csv(uacr_inputs,  prevent_uacr,  "vignette_uacr.csv")
  hba1c_path <- generate_csv(hba1c_inputs, prevent_hba1c, "vignette_hba1c.csv")
  sdi_path   <- generate_csv(sdi_inputs,   prevent_sdi,   "vignette_sdi.csv")
  full_path  <- generate_csv(full_inputs,  prevent_full,  "vignette_full.csv")

  # --- MANIFEST.json -------------------------------------------------------

  sha256_file <- function(path) digest::digest(file = path, algo = "sha256")

  files_block <- list(
    `vignette_base.csv`  = list(rows = nrow(base_inputs),  sha256 = sha256_file(base_path)),
    `vignette_uacr.csv`  = list(rows = nrow(uacr_inputs),  sha256 = sha256_file(uacr_path)),
    `vignette_hba1c.csv` = list(rows = nrow(hba1c_inputs), sha256 = sha256_file(hba1c_path)),
    `vignette_sdi.csv`   = list(rows = nrow(sdi_inputs),   sha256 = sha256_file(sdi_path)),
    `vignette_full.csv`  = list(rows = nrow(full_inputs),  sha256 = sha256_file(full_path))
  )

  manifest <- list(
    upstream_repo       = "AHA-DS-Analytics/PREVENT",
    upstream_commit_sha = PINNED_SHA,
    package_version     = as.character(packageVersion("AHAprevent")),
    r_version           = paste(R.version$major, R.version$minor, sep = "."),
    files               = files_block
  )

  manifest_path <- file.path(OUT_DIR, "MANIFEST.json")
  writeLines(
    jsonlite::toJSON(manifest, pretty = TRUE, auto_unbox = TRUE),
    con = manifest_path
  )
  message("wrote ", manifest_path)

  total_rows <- sum(vapply(files_block, function(x) x$rows, integer(1)))
  message(sprintf("done: %d files, %d rows total", length(files_block), total_rows))
  ```

- [ ] **Step 3.3: Lint-check the script can at least be parsed.**

  Run: `Rscript -e 'parse("scripts/regenerate_vignette_csvs.R")'`
  Expected: silent (no parse errors).

---

### Task 4: Run the generator

**Files:** writes `tests/new_data/*.csv` and `tests/new_data/MANIFEST.json`

- [ ] **Step 4.1: Run from repo root.**

  Run: `Rscript scripts/regenerate_vignette_csvs.R`
  Expected output:
  ```
  wrote tests/new_data/vignette_base.csv  ( 5 rows)
  wrote tests/new_data/vignette_uacr.csv  ( 5 rows)
  wrote tests/new_data/vignette_hba1c.csv ( 5 rows)
  wrote tests/new_data/vignette_sdi.csv   ( 5 rows)
  wrote tests/new_data/vignette_full.csv  (10 rows)
  wrote tests/new_data/MANIFEST.json
  done: 5 files, 30 rows total
  ```

- [ ] **Step 4.2: Inspect outputs.**

  Run: `ls -la tests/new_data/ && wc -l tests/new_data/*.csv`
  Expected: 5 CSVs + `MANIFEST.json` present; line counts are header+rows
  (6, 6, 6, 6, 11).

---

### Task 5: Verify outputs

**Files:** none (read-only inspection)

- [ ] **Step 5.1: Schema check.**

  Run:
  ```
  for f in tests/new_data/vignette_*.csv; do echo "=== $f ==="; head -1 "$f"; done
  ```
  Expected: each header matches the corresponding existing
  `tests/data/vignette_*.csv` header exactly. Cross-check:
  ```
  for v in base uacr hba1c sdi full; do
    diff <(head -1 tests/data/vignette_$v.csv) <(head -1 tests/new_data/vignette_$v.csv) \
      && echo "$v: schema match"
  done
  ```
  Expected: 5 lines `<v>: schema match`.

- [ ] **Step 5.2: Partial-NaN audit (per spec §3 row tables).**

  For each CSV, confirm partial-NaN rows have NaN in exactly the
  columns predicted in §3 — and only those columns. Use:
  ```
  python -c "
  import pandas as pd
  for v in ['base', 'uacr', 'hba1c', 'sdi', 'full']:
      df = pd.read_csv(f'tests/new_data/vignette_{v}.csv')
      out_cols = [c for c in df.columns if c.startswith(f'prevent_{v}_')]
      print(f'\n=== vignette_{v}.csv ===')
      print(df[out_cols].isna())
  "
  ```
  Cross-reference each row's NaN bitmap against the row's documented
  "expected NaN pattern" in §3. If any row disagrees with the §3
  prediction, the R package is the oracle — investigate but do not
  alter the CSV; instead update the README to describe the actual
  observed behavior.

- [ ] **Step 5.3: Plausibility check.**

  Run:
  ```
  python -c "
  import pandas as pd
  for v in ['base', 'uacr', 'hba1c', 'sdi', 'full']:
      df = pd.read_csv(f'tests/new_data/vignette_{v}.csv')
      out_cols = [c for c in df.columns if c.startswith(f'prevent_{v}_')]
      vals = df[out_cols].stack().dropna()
      print(f'{v:6s}: min={vals.min():.4f}, max={vals.max():.4f}, count={len(vals)}')
      assert vals.min() > 0, f'{v}: non-positive risk found'
      assert vals.max() < 100, f'{v}: risk >= 100 found'
  "
  ```
  Expected: every variant shows `min > 0` and `max < 100`. Eyeball
  that ASCVD ≤ CVD on each row (ASCVD is a subset event of total
  CVD).

---

### Task 6: Reproducibility check

**Files:** none

- [ ] **Step 6.1: Re-run the generator.**

  Run: `Rscript scripts/regenerate_vignette_csvs.R`
  Expected: identical output to Task 4.1.

- [ ] **Step 6.2: Confirm `git diff` is empty.**

  Run: `git diff tests/new_data/`
  Expected: no output. Reproducibility holds (no timestamps in
  manifest, deterministic R outputs, deterministic ordering).

---

### Task 7: Write `tests/new_data/README.md`

**Files:** Create `tests/new_data/README.md`

- [ ] **Step 7.1: Write the README with the content below.**

  ```markdown
  # License-Clean Ground-Truth Test Data

  ## Provenance

  - **Inputs**: synthetic patient profiles authored fresh for this
    project. No values are copied from the existing `tests/data/`
    CSVs, the upstream R vignette, or any artifact in
    `references/`.
  - **Outputs**: numerical results from running the upstream
    `AHAprevent` R package
    ([`AHA-DS-Analytics/PREVENT`](https://github.com/AHA-DS-Analytics/PREVENT))
    as a black-box oracle on the synthetic inputs. Numerical outputs
    are facts, not derivative work, so this dataset is unconstrained
    by the GPL-3 licence on the upstream R package.
  - **Why a parallel directory** (rather than replacing
    `tests/data/`): the existing CSVs are derived from the GPL-3 R
    vignette HTML and are kept untouched for the current Python
    package. This new dataset will serve a future clean-room rewrite.

  ## Files

  | File | Rows | Purpose |
  |---|---|---|
  | `vignette_base.csv`  | 5  | base model parity (no addons) |
  | `vignette_uacr.csv`  | 5  | UACR-addon parity |
  | `vignette_hba1c.csv` | 5  | HbA1c-addon parity |
  | `vignette_sdi.csv`   | 5  | SDI-addon parity |
  | `vignette_full.csv`  | 10 | full model (all 3 addons) parity |
  | `MANIFEST.json`      | –  | pinned upstream SHA, R / package versions, per-CSV SHA256 |

  Each CSV has all input columns followed by six output columns
  (`prevent_<variant>_{10,30}yr_{CVD,ASCVD,HF}`). Empty cell = NaN
  (matching the upstream R package's missing-value handling).

  ## Coverage

  Every CSV mixes fully-valid patients (varied risk profiles, both
  sexes, three age bands inside 30–79) with partial-NaN cases that
  exercise specific masking rules from
  [`pyahaprevent/validation.py`](../../pyahaprevent/validation.py).
  See `specs/04-add-license-clean-ground-truth-test-data.md` §3 for
  the full row-by-row coverage table.

  Plausibility ranges for fully-valid rows: SBP 110–160, TC 150–280,
  HDL 35–75, BMI 22–35, eGFR 60–110, UACR 5–60, HbA1c 5.0–7.5, SDI
  1–10.

  ## Reproducibility

  The generator is `scripts/regenerate_vignette_csvs.R`. Inputs are
  hard-coded and deterministic; outputs are deterministic given the
  pinned upstream commit. Re-running the generator on the same pinned
  SHA produces bit-identical CSVs and `MANIFEST.json`.

  ### Drift-check recipe

  Requires read access to the (private) upstream repo. Sketch:

  ```
  # 1. Refresh the pinned upstream commit
  rm -rf /tmp/aha_prevent_upstream
  git clone https://github.com/AHA-DS-Analytics/PREVENT.git \
    /tmp/aha_prevent_upstream
  git -C /tmp/aha_prevent_upstream \
    checkout f2d830a48be83f030f2221e3e12404c16ba4b8ef
  R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz
  # 2. Re-run the generator
  Rscript scripts/regenerate_vignette_csvs.R
  # 3. Diff
  git diff tests/new_data/
  ```

  - **Empty diff** = reproducible. All good.
  - **Non-empty diff under the same pinned SHA** = bug to investigate
    (R install corruption, missing helper package, etc.).
  - **Non-empty diff after deliberately bumping the pinned SHA** =
    expected upstream change. Review row-by-row, then update the
    pinned SHA in both the script and `MANIFEST.json` consumers, and
    commit the new CSVs as a deliberate dataset bump.

  ## Follow-up

  A scheduled CI job that runs the drift-check recipe monthly against
  upstream `main` is tracked in <GH-ISSUE-LINK> (see Task 8 of
  `specs/04-add-license-clean-ground-truth-test-data.md`).
  ```

  *Note:* `<GH-ISSUE-LINK>` is filled in after Task 8 creates the
  issue.

---

### Task 8: Open the GitHub issue for the monthly-parity CI follow-up

**Files:** none (creates a GitHub issue via `gh`)

- [ ] **Step 8.1: Confirm `gh` is authenticated.**

  Run: `gh auth status`
  Expected: shows logged-in account. If not, stop and ask the user
  to authenticate.

- [ ] **Step 8.2: Create the issue.**

  Run:
  ```
  gh issue create --title "CI: monthly upstream-AHAprevent drift check" --body "$(cat <<'EOF'
  ## Context

  We pin a specific upstream commit of `AHA-DS-Analytics/PREVENT`
  when generating `tests/new_data/`. If upstream changes its math,
  our committed ground-truth CSVs silently become out-of-date with
  reality. We need a heartbeat that catches this.

  ## Proposed CI job

  - Schedule: monthly (`cron: "0 9 1 * *"`)
  - Requirements: a repo secret with read access to the (private)
    `AHA-DS-Analytics/PREVENT` repo.
  - Steps:
    1. Set up R + install helpers `jsonlite`, `digest`.
    2. `git clone` upstream at `main` (NOT the pinned SHA), then
       `R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz`.
    3. Run `Rscript scripts/regenerate_vignette_csvs.R`.
    4. `git diff --quiet tests/new_data/`. If diff is non-empty,
       open / update an issue with the row-level diff.

  ## Out of scope here

  - Whether to auto-bump the pinned SHA on diff (probably not — bumps
    should be reviewed by a human).
  - Whether to also diff the existing `tests/data/` (no — those are
    frozen for the current GPL-3 Python port).
  - Public mirror or CRAN fallback if upstream visibility changes.

  ## References

  - `specs/04-add-license-clean-ground-truth-test-data.md` §6 (drift
    detection)
  - `tests/new_data/README.md` (drift-check recipe)
  EOF
  )"
  ```
  Expected: prints the new issue URL. Note the URL.

- [ ] **Step 8.3: Insert the issue URL into the README.**

  Edit `tests/new_data/README.md`, replacing `<GH-ISSUE-LINK>` with
  the URL from Step 8.2.

---

### Task 9: Stage and commit

**Files:** all of the above

- [ ] **Step 9.1: Show the diff for review.**

  Run: `git status && git diff --stat`
  Expected: shows the new files under `scripts/`, `tests/new_data/`,
  and `specs/`.

- [ ] **Step 9.2: Stage the deliberate additions only (avoid
  accidentally staging `.DS_Store`).**

  Run:
  ```
  git add scripts/regenerate_vignette_csvs.R \
          tests/new_data/ \
          specs/04-add-license-clean-ground-truth-test-data.md
  ```

- [ ] **Step 9.3: Show the proposed commit message and wait for
  user approval before committing.** Per CLAUDE.md the commit must be
  approved separately.

  Proposed message:
  ```
  test(new_data): add license-clean ground-truth dataset

  Per specs/04-add-license-clean-ground-truth-test-data.md:
  - Add scripts/regenerate_vignette_csvs.R: black-box oracle run of
    upstream AHAprevent (pinned SHA) on synthetic inputs.
  - Add tests/new_data/ with 30 rows across 5 CSVs + MANIFEST.json
    recording pinned SHA, R/package versions, and per-CSV SHA256.
  - Cover both fully-valid and partial-NaN cases (rules 3, 4, 5,
    11, 12, 13, 14, 15) so the future clean-room Python rewrite has
    end-to-end parity targets.
  - tests/new_data/README.md documents provenance, schema, coverage,
    and the drift-check recipe.
  ```

- [ ] **Step 9.4: After explicit approval, commit:**

  ```
  git commit -m "$(cat <<'EOF'
  test(new_data): add license-clean ground-truth dataset

  Per specs/04-add-license-clean-ground-truth-test-data.md:
  - Add scripts/regenerate_vignette_csvs.R: black-box oracle run of
    upstream AHAprevent (pinned SHA) on synthetic inputs.
  - Add tests/new_data/ with 30 rows across 5 CSVs + MANIFEST.json
    recording pinned SHA, R/package versions, and per-CSV SHA256.
  - Cover both fully-valid and partial-NaN cases (rules 3, 4, 5,
    11, 12, 13, 14, 15) so the future clean-room Python rewrite has
    end-to-end parity targets.
  - tests/new_data/README.md documents provenance, schema, coverage,
    and the drift-check recipe.
  EOF
  )"
  ```

- [ ] **Step 9.5: Ask the user whether to pull-then-push.** Per
  CLAUDE.md, do not push without explicit approval.

---

## 9. Self-review (run before declaring complete)

Run through the writing-plans skill's self-review checklist:

1. **Spec coverage:** Every "In scope" item in §0 has a task?
   - Generator script → Task 3 ✓
   - 5 CSVs + manifest → Task 4 (generated by Task 3 script) ✓
   - README → Task 7 ✓
   - Drift recipe → §6 + Task 7 README content ✓
   - GH issue for follow-up → Task 8 ✓

2. **Placeholder scan:** No `TBD`/`TODO`/`later`/etc. in any task
   step. The only `<...>` placeholders are: `<GH-ISSUE-LINK>` (Task
   7), `<some-version>` (Task 2.3 expected output, intentional
   wildcard), and `<filled by script>` (in §5 manifest example,
   describing what the script writes). All are intentional and
   resolved by the noted task.

3. **Type / name consistency:**
   - File paths: `tests/new_data/`, `scripts/regenerate_vignette_csvs.R`,
     `MANIFEST.json` used consistently throughout.
   - Pinned SHA `f2d830a48be83f030f2221e3e12404c16ba4b8ef` used
     verbatim in §1, Task 2.2, Task 3 script, and Task 7 README.
   - R function names (`prevent_base`, `prevent_uacr`, etc.) match
     the upstream API documented in `references/AHAprevent/R/AHA_prevent_equations.R`.
