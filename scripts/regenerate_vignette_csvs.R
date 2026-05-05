#!/usr/bin/env Rscript
# Regenerate license-clean ground-truth CSVs in tests/new_data/.
#
# Strategy: run the upstream AHAprevent R package as a black-box oracle
# on synthetic patient inputs we authored from scratch. Numerical
# outputs are facts, not derivative work. See
# specs/04-add-license-clean-ground-truth-test-data.md for the full
# design and per-row coverage table.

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
  # row 2: rule 3 (age 60) -- M high UACR -> 30yr NaN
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
  # row 2: rule 3 (age 62) -- M diabetic -> 30yr NaN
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
  # row 2: rule 3 (age 60) -- M high SDI -> 30yr NaN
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

# Upstream prevent_*() functions return data.frames whose six output
# columns are list-columns (each cell is a length-1 list of either
# numeric or logical NA). Flatten to plain numeric vectors so write.csv
# can encode them.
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

generate_csv <- function(inputs, fn, outfile) {
  outputs  <- do.call(fn, as.list(inputs))
  outputs  <- unwrap_outputs(outputs)
  combined <- cbind(inputs, outputs)
  out_path <- file.path(OUT_DIR, outfile)
  write.csv(combined, out_path, row.names = FALSE, na = "", quote = FALSE)
  message(sprintf("wrote %-32s (%2d rows)", out_path, nrow(combined)))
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
