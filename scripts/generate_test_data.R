#!/usr/bin/env Rscript
# Generate ground-truth test data in tests/new_data/.
#
# Build a fresh test dataset: simulate patient profiles by seeded-random
# sampling from clinically plausible ranges, mutate a handful of rows
# post-hoc to inject NaN / rule-3 age triggers, then ask the AHAprevent
# R package to compute the expected outputs. See specs/04 for the full
# design and per-row coverage table.

# AHAprevent upstream commit pinned for reproducibility.
PINNED_SHA <- "f2d830a48be83f030f2221e3e12404c16ba4b8ef"
#
# One-time install of the AHAprevent R package (the repo's layout is
# non-standard, so install the shipped tarball directly):
#   git clone https://github.com/AHA-DS-Analytics/PREVENT.git /tmp/aha_prevent_upstream
#   git -C /tmp/aha_prevent_upstream checkout f2d830a48be83f030f2221e3e12404c16ba4b8ef
#   R CMD INSTALL /tmp/aha_prevent_upstream/R/AHAprevent_1.0.0.tar.gz
# Run:
#   Rscript scripts/generate_test_data.R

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
# Inputs come from seeded RNG sampling over clinically plausible ranges;
# specific rows are then mutated post-hoc to inject the partial-NaN
# triggers we want to cover. Everything is deterministic: same seed in,
# same data out.

# sample_valid_patients(n)
# Returns n simulated patients as a data.frame with the 11 base input
# columns. Each column is drawn independently from a clinically
# plausible range. Age is capped at 59 so any age-related triggers can
# be applied later by the caller without ambiguity.
sample_valid_patients <- function(n) {
  data.frame(
    sex     = sample(c(0L, 1L),  n, replace = TRUE),
    age     = sample(30:59,      n, replace = TRUE),
    tc      = sample(150:280,    n, replace = TRUE),
    hdl     = sample(35:75,      n, replace = TRUE),
    sbp     = sample(110:160,    n, replace = TRUE),
    dm      = sample(c(0L, 1L),  n, replace = TRUE),
    smoking = sample(c(0L, 1L),  n, replace = TRUE),
    bmi     = round(runif(n, 22, 35), 1),
    egfr    = sample(60:110,     n, replace = TRUE),
    bptreat = sample(c(0L, 1L),  n, replace = TRUE),
    statin  = sample(c(0L, 1L),  n, replace = TRUE)
  )
}

# Per-CSV deterministic seeds (any stable integers; chosen YYYYMMDD-ish).
SEED_BASE  <- 20260505L
SEED_UACR  <- 20260506L
SEED_HBA1C <- 20260507L
SEED_SDI   <- 20260508L
SEED_FULL  <- 20260509L

# test_data_base.csv (5 rows)
# - rows 1-2: fully valid (random)
# - row 3: rule 3 (age forced to 65 -> 30yr NaN)
# - row 4: rule 5 (HDL forced to NA -> CVD/ASCVD NaN)
# - row 5: rule 12 (BMI forced to NA -> HF NaN)
set.seed(SEED_BASE)
base_inputs <- sample_valid_patients(5)
base_inputs$age[3] <- 65L
base_inputs$hdl[4] <- NA_integer_
base_inputs$bmi[5] <- NA_real_

# test_data_uacr.csv (5 rows)
# - rows 1: fully valid (random)
# - row 2: rule 3 (age forced to 60 -> 30yr NaN)
# - row 3: rule 13 missing-coef path (UACR forced to NA)
# - row 4: rule 3 (age forced to 70 -> 30yr NaN)
# - row 5: rule 12 (BMI forced to NA -> HF NaN)
set.seed(SEED_UACR)
uacr_inputs <- cbind(
  sample_valid_patients(5),
  uacr = round(runif(5, 5, 60), 1)
)
uacr_inputs$age[2]  <- 60L
uacr_inputs$uacr[3] <- NA_real_
uacr_inputs$age[4]  <- 70L
uacr_inputs$bmi[5]  <- NA_real_

# test_data_hba1c.csv (5 rows)
# - row 1: fully valid (random)
# - row 2: rule 3 (age forced to 62 -> 30yr NaN)
# - row 3: rule 14 missing-coef path (HbA1c forced to NA)
# - row 4: rule 4 (TC forced to NA -> CVD/ASCVD NaN)
# - row 5: rule 11 (statin forced to NA -> CVD/ASCVD NaN)
set.seed(SEED_HBA1C)
hba1c_inputs <- cbind(
  sample_valid_patients(5),
  hba1c = round(runif(5, 5.0, 7.5), 1)
)
hba1c_inputs$age[2]    <- 62L
hba1c_inputs$hba1c[3]  <- NA_real_
hba1c_inputs$tc[4]     <- NA_integer_
hba1c_inputs$statin[5] <- NA_integer_

# test_data_sdi.csv (5 rows)
# - row 1: fully valid (random)
# - row 2: rule 3 (age forced to 60 -> 30yr NaN)
# - row 3: rule 15 missing-coef path (SDI forced to NA)
# - row 4: rule 5 (HDL forced to NA -> CVD/ASCVD NaN)
# - row 5: rule 3 (age forced to 60 -> 30yr NaN)
set.seed(SEED_SDI)
sdi_inputs <- cbind(
  sample_valid_patients(5),
  sdi = sample(1:10, 5, replace = TRUE)
)
sdi_inputs$age[2] <- 60L
sdi_inputs$sdi[3] <- NA_integer_
sdi_inputs$hdl[4] <- NA_integer_
sdi_inputs$age[5] <- 60L

# test_data_full.csv (10 rows)
# - rows 1-4: fully valid (random)
# - row 5: rules 13+14+15 missing-coef paths (uacr=hba1c=sdi=NA)
# - row 6: rule 5 (HDL forced to NA -> CVD/ASCVD NaN)
# - row 7: rule 4 (TC forced to NA -> CVD/ASCVD NaN)
# - row 8: rule 12 (BMI forced to NA -> HF NaN)
# - row 9: rule 11 (statin forced to NA -> CVD/ASCVD NaN)
# - row 10: rule 3 (age forced to 72 -> 30yr NaN)
set.seed(SEED_FULL)
full_inputs <- cbind(
  sample_valid_patients(10),
  uacr  = round(runif(10, 5, 60), 1),
  hba1c = round(runif(10, 5.0, 7.5), 1),
  sdi   = sample(1:10, 10, replace = TRUE)
)
full_inputs$uacr[5]    <- NA_real_
full_inputs$hba1c[5]   <- NA_real_
full_inputs$sdi[5]     <- NA_integer_
full_inputs$hdl[6]     <- NA_integer_
full_inputs$tc[7]      <- NA_integer_
full_inputs$bmi[8]     <- NA_real_
full_inputs$statin[9]  <- NA_integer_
full_inputs$age[10]    <- 72L

# --- Generate outputs ----------------------------------------------------

# unwrap_outputs(outputs)
# The AHAprevent functions return a data.frame whose six output columns
# are list-columns (each cell is a length-1 list holding a number or a
# logical NA). Turn those list-columns back into plain numeric columns
# so write.csv can save them.
unwrap_outputs <- function(outputs) {
  flat <- lapply(outputs, function(col) {
    vapply(
      col,
      function(cell) {
        if (length(cell) == 0) NA_real_ else as.numeric(cell[[1]])
      },
      FUN.VALUE = numeric(1)
    )
  })
  as.data.frame(flat, stringsAsFactors = FALSE, check.names = FALSE)
}

# generate_csv(inputs, fn, outfile)
# Run an AHAprevent prediction function on the input table, flatten its
# list-columns, glue inputs and outputs side by side, and save the
# combined table to OUT_DIR/<outfile>. Returns the path written.
generate_csv <- function(inputs, fn, outfile) {
  outputs  <- do.call(fn, as.list(inputs))
  outputs  <- unwrap_outputs(outputs)
  combined <- cbind(inputs, outputs)
  out_path <- file.path(OUT_DIR, outfile)
  write.csv(combined, out_path, row.names = FALSE, na = "", quote = FALSE)
  message(sprintf("wrote %-32s (%2d rows)", out_path, nrow(combined)))
  out_path
}

base_path  <- generate_csv(base_inputs,  prevent_base,  "test_data_base.csv")
uacr_path  <- generate_csv(uacr_inputs,  prevent_uacr,  "test_data_uacr.csv")
hba1c_path <- generate_csv(hba1c_inputs, prevent_hba1c, "test_data_hba1c.csv")
sdi_path   <- generate_csv(sdi_inputs,   prevent_sdi,   "test_data_sdi.csv")
full_path  <- generate_csv(full_inputs,  prevent_full,  "test_data_full.csv")

# --- MANIFEST.json -------------------------------------------------------

# sha256_file(path)
# SHA256 of a file's bytes. Used to record per-CSV hashes in the manifest.
sha256_file <- function(path) digest::digest(file = path, algo = "sha256")

files_block <- list(
  `test_data_base.csv`  = list(rows = nrow(base_inputs),  sha256 = sha256_file(base_path)),
  `test_data_uacr.csv`  = list(rows = nrow(uacr_inputs),  sha256 = sha256_file(uacr_path)),
  `test_data_hba1c.csv` = list(rows = nrow(hba1c_inputs), sha256 = sha256_file(hba1c_path)),
  `test_data_sdi.csv`   = list(rows = nrow(sdi_inputs),   sha256 = sha256_file(sdi_path)),
  `test_data_full.csv`  = list(rows = nrow(full_inputs),  sha256 = sha256_file(full_path))
)

manifest <- list(
  upstream_repo       = "AHA-DS-Analytics/PREVENT",
  upstream_commit_sha = PINNED_SHA,
  package_version     = as.character(packageVersion("AHAprevent")),
  r_version           = paste(R.version$major, R.version$minor, sep = "."),
  files                = files_block
)

manifest_path <- file.path(OUT_DIR, "MANIFEST.json")
writeLines(
  jsonlite::toJSON(manifest, pretty = TRUE, auto_unbox = TRUE),
  con = manifest_path
)
message("wrote ", manifest_path)

total_rows <- sum(vapply(files_block, function(x) x$rows, integer(1)))
message(sprintf("done: %d files, %d rows total", length(files_block), total_rows))
