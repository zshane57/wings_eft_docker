#!/usr/bin/env Rscript
# -----------------------------------------------------------------------------
# process_features_batch.R — batched counterpart of process_features.R
#
# Reads a text manifest containing one contour-CSV path per line. EFD extraction
# and scale/rotation/phase normalisation use the same operations and constants
# as the established single-sample script. LDA assets are loaded once; the
# existing testing set and all valid new samples are projected as matrices.
# Writes one full GUIDE input whose final N rows correspond to the valid new
# samples, and one N-row CSV with 80 normalised EFD + 24 centred LDA features.
#
# Invalid contour files are recorded in BATCH_STATUS_TSV and skipped. GUIDE
# classification is performed by run_workflow_batch.sh after this script.
#
# Usage:
#   Rscript process_features_batch.R <manifest.txt> <output_file> [species] [family]
# -----------------------------------------------------------------------------

suppressMessages({
  if (!requireNamespace("Momocs", quietly = TRUE)) {
    stop("The Momocs package is required; use the classification Docker image.")
  }
  library(Momocs)
  library(MASS)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript process_features_batch.R <manifest.txt> <output_file> [species] [family]")
}
manifest_path <- args[[1]]
output_file <- args[[2]]
new_species_label <- if (length(args) >= 3) args[[3]] else "C.vicina"

family_map <- c(
  "C.vicina" = "Calliphoridae", "Ch.albiceps" = "Calliphoridae",
  "Ch.bezziana" = "Calliphoridae", "Ch.megacephala" = "Calliphoridae",
  "Ch.nigripes" = "Calliphoridae", "Ch.rufifacies" = "Calliphoridae",
  "L.sericata" = "Calliphoridae", "A.gressitti" = "Sarcophagidae",
  "B.karnyi" = "Sarcophagidae", "Le.alba" = "Sarcophagidae",
  "Z.aquila" = "Sarcophagidae", "S.princeps" = "Sarcophagidae",
  "Sy.nudiseta" = "Muscidae"
)
if (length(args) >= 4) {
  new_family_label <- args[[4]]
} else if (new_species_label %in% names(family_map)) {
  new_family_label <- family_map[[new_species_label]]
} else {
  stop(sprintf("Species '%s' not in family map; pass its family as the 4th argument.",
               new_species_label))
}

if (!file.exists(manifest_path)) {
  stop(sprintf("Contour manifest not found: %s", manifest_path))
}
coord_csvs <- trimws(readLines(manifest_path, warn = FALSE))
coord_csvs <- coord_csvs[nzchar(coord_csvs)]
if (length(coord_csvs) == 0) {
  stop("The contour manifest is empty.")
}

sample_name_from_path <- function(path) {
  name <- tools::file_path_sans_ext(basename(path))
  prefix <- "contours_coordinates_"
  if (startsWith(name, prefix)) {
    name <- substring(name, nchar(prefix) + 1)
  }
  name <- gsub(" ", "_", name, fixed = TRUE)
  if (!nzchar(name)) "sample" else name
}
sample_names <- vapply(coord_csvs, sample_name_from_path, character(1))
if (anyDuplicated(sample_names)) {
  stop("Sample names derived from the contour filenames must be unique.")
}

status_path <- Sys.getenv("BATCH_STATUS_TSV", "batch_feature_status.tsv")
status_dir <- dirname(status_path)
if (!dir.exists(status_dir)) {
  dir.create(status_dir, recursive = TRUE, showWarnings = FALSE)
}
status_df <- data.frame(
  input = coord_csvs,
  sample_name = sample_names,
  status = "pending",
  error = "",
  stringsAsFactors = FALSE
)
write_status <- function() {
  # Keep the report machine-readable even when an R error contains whitespace.
  clean <- status_df
  clean$input <- gsub("[\t\r\n]+", " ", clean$input)
  clean$sample_name <- gsub("[\t\r\n]+", " ", clean$sample_name)
  clean$status <- gsub("[\t\r\n]+", " ", clean$status)
  clean$error <- gsub("[\t\r\n]+", " ", clean$error)
  write.table(clean, status_path, sep = "\t", quote = FALSE,
              row.names = FALSE, col.names = TRUE)
}
write_status()

source("normalisation_scale_rotate_phase.R")
H <- 10
coefficient_names <- c(paste0("a", 1:H), paste0("b", 1:H),
                       paste0("c", 1:H), paste0("d", 1:H))

# --- The following contour operations mirror process_features.R --------------
extract_efourier_coefficients <- function(raw_coe, harmonics = H) {
  if (!is.list(raw_coe)) stop("efourier() output must be a list")
  coeff_names <- c("an", "bn", "cn", "dn")
  coeffs <- list()
  for (name in coeff_names) {
    if (!name %in% names(raw_coe)) {
      stop(sprintf("efourier() output is missing '%s' coefficient list", name))
    }
    values <- raw_coe[[name]]
    if (is.list(values)) values <- unlist(values, use.names = FALSE)
    values <- as.numeric(values)
    if (length(values) < harmonics) {
      stop(sprintf("Expected at least %d coefficients for '%s', got %d",
                   harmonics, name, length(values)))
    }
    coeffs[[name]] <- values[seq_len(harmonics)]
  }
  coeffs
}

canonicalise_direction <- function(m) {
  norm_d1 <- function(mm) {
    ef <- tryCatch(efourier(mm, nb.h = H, norm = TRUE),
                   error = function(e) efourier(Momocs::coo(mm), nb.h = H, norm = TRUE))
    co <- extract_efourier_coefficients(ef, H)
    df <- as.data.frame(t(c(co$an, co$bn, co$cn, co$dn)), stringsAsFactors = FALSE)
    names(df) <- coefficient_names
    res <- normalize_row(df[1, , drop = FALSE], H)
    res$final$dn[1]
  }
  if (norm_d1(m) > 0) {
    cat("  [direction] d1 > 0: reversing contour point order to match training convention\n")
    m[nrow(m):1, , drop = FALSE]
  } else {
    m
  }
}

process_contour_csv <- function(coord_csv, sample_name) {
  coords <- read.csv(coord_csv, header = TRUE, stringsAsFactors = FALSE)
  required_cols <- c("dm_x", "dm_y", "pa2r_x", "pa2r_y")
  missing_cols <- setdiff(required_cols, names(coords))
  if (length(missing_cols) > 0) {
    stop(sprintf("Missing required columns: %s. Available: %s",
                 paste(missing_cols, collapse = ", "),
                 paste(names(coords), collapse = ", ")))
  }
  dm_matrix <- cbind(as.numeric(coords$dm_x), as.numeric(coords$dm_y))
  dm_matrix <- na.omit(dm_matrix)
  pa2r_matrix <- cbind(as.numeric(coords$pa2r_x), as.numeric(coords$pa2r_y))
  pa2r_matrix <- na.omit(pa2r_matrix)
  dm_matrix <- canonicalise_direction(dm_matrix)
  pa2r_matrix <- canonicalise_direction(pa2r_matrix)
  if (nrow(dm_matrix) < 6) {
    stop(sprintf("DM: needs at least 6 contour points for EFD (10 harmonics), got %d",
                 nrow(dm_matrix)))
  }
  if (nrow(pa2r_matrix) < 6) {
    stop(sprintf("PA2R: needs at least 6 contour points for EFD (10 harmonics), got %d",
                 nrow(pa2r_matrix)))
  }
  tryCatch({
    raw_dm <- efourier(dm_matrix, H, norm = TRUE)
    raw_pa2r <- efourier(pa2r_matrix, H, norm = TRUE)
  }, error = function(e) {
    dm_coo <- Momocs::coo(dm_matrix)
    pa2r_coo <- Momocs::coo(pa2r_matrix)
    raw_dm <<- efourier(dm_coo, H, norm = TRUE)
    raw_pa2r <<- efourier(pa2r_coo, H, norm = TRUE)
  })
  coeff_dm <- extract_efourier_coefficients(raw_dm, H)
  coeff_pa2r <- extract_efourier_coefficients(raw_pa2r, H)
  vec_dm <- c(coeff_dm$an, coeff_dm$bn, coeff_dm$cn, coeff_dm$dn)
  vec_pa2r <- c(coeff_pa2r$an, coeff_pa2r$bn, coeff_pa2r$cn, coeff_pa2r$dn)

  df_dm <- as.data.frame(t(vec_dm), stringsAsFactors = FALSE)
  names(df_dm) <- coefficient_names
  df_dm$name <- sample_name
  df_dm$species <- new_species_label
  df_dm$family <- new_family_label
  df_dm <- df_dm[, c("name", "species", "family", coefficient_names)]
  df_pa2r <- as.data.frame(t(vec_pa2r), stringsAsFactors = FALSE)
  names(df_pa2r) <- coefficient_names
  df_pa2r$name <- sample_name
  df_pa2r$species <- new_species_label
  df_pa2r$family <- new_family_label
  df_pa2r <- df_pa2r[, c("name", "species", "family", coefficient_names)]
  list(dm = df_dm, pa2r = df_pa2r)
}

apply_pipeline <- function(df_row) {
  results <- normalize_row(df_row[1, , drop = FALSE], H)
  list(an = results$final$an, bn = results$final$bn,
       cn = results$final$cn, dn = results$final$dn)
}

# --- EFD extraction and normalisation; one bad sample does not abort ---------
valid_names <- character(0)
valid_dm <- list()
valid_pa2r <- list()
for (i in seq_along(coord_csvs)) {
  cat(sprintf("Processing batch sample %d/%d: %s\n",
              i, length(coord_csvs), coord_csvs[[i]]))
  if (!file.exists(coord_csvs[[i]])) {
    status_df$status[[i]] <- "error"
    status_df$error[[i]] <- "Coordinate CSV not found."
    write_status()
    next
  }
  attempt <- tryCatch({
    result <- process_contour_csv(coord_csvs[[i]], sample_names[[i]])
    norm_dm <- apply_pipeline(result$dm)
    norm_pa2r <- apply_pipeline(result$pa2r)
    list(
      dm = as.numeric(c(norm_dm$an, norm_dm$bn, norm_dm$cn, norm_dm$dn)),
      pa2r = as.numeric(c(norm_pa2r$an, norm_pa2r$bn,
                          norm_pa2r$cn, norm_pa2r$dn))
    )
  }, error = function(e) list(error = conditionMessage(e)))
  if (!is.null(attempt$error)) {
    status_df$status[[i]] <- "error"
    status_df$error[[i]] <- attempt$error
    cat(sprintf("  Skipping %s: %s\n", coord_csvs[[i]], status_df$error[[i]]))
    write_status()
    next
  }
  valid_names <- c(valid_names, sample_names[[i]])
  valid_dm[[length(valid_dm) + 1]] <- attempt$dm
  valid_pa2r[[length(valid_pa2r) + 1]] <- attempt$pa2r
  status_df$status[[i]] <- "features_ok"
  write_status()
}

cat(sprintf("EFD/normalisation complete: %d valid, %d invalid.\n",
            length(valid_names), nrow(status_df) - length(valid_names)))
if (length(valid_names) == 0) {
  cat("No valid samples; skipping LDA and GUIDE.\n")
  quit(save = "no", status = 0)
}

coef_matrix <- function(rows) {
  mat <- matrix(unlist(rows, use.names = FALSE), nrow = length(rows), byrow = TRUE)
  colnames(mat) <- coefficient_names
  mat
}
new_dm_coef <- coef_matrix(valid_dm)
new_pa2r_coef <- coef_matrix(valid_pa2r)

dm_loadings_path <- "lda_loadings_fold_1_dm.txt"
dm_mean_path <- "mean_ld_train_fd_1_dm.rds"
pa2r_loadings_path <- "lda_loadings_fold_1_pa2r.txt"
pa2r_mean_path <- "mean_ld_train_fd_1_pa2r.rds"
base_training_path <- "guide_input/combined_fd1_dmpa2r_data.txt"

# --- One matrix projection per cell, with each LDA asset loaded once ---------
project_matrix_and_center_lda <- function(coef_mat, loadings_path,
                                          mean_rds_path, cell_name) {
  if (!file.exists(loadings_path)) {
    stop(sprintf("LDA loadings file not found: %s", loadings_path))
  }
  loadings_mat <- as.matrix(read.table(loadings_path, header = TRUE, row.names = 1,
                                       sep = "\t", check.names = FALSE))
  cols_to_remove <- c("a1", "b1", "c1")
  mat_37 <- coef_mat[, !colnames(coef_mat) %in% cols_to_remove, drop = FALSE]
  if (!all(colnames(mat_37) == rownames(loadings_mat))) {
    mat_37 <- mat_37[, rownames(loadings_mat), drop = FALSE]
  }
  ld_raw <- mat_37 %*% loadings_mat
  if (!file.exists(mean_rds_path)) {
    stop(sprintf("Mean LDA RDS file not found: %s", mean_rds_path))
  }
  mean_ld_train <- as.numeric(readRDS(mean_rds_path))
  ld_centered <- sweep(ld_raw, 2, mean_ld_train, FUN = "-")
  colnames(ld_centered) <- paste0(cell_name, "-LD", 1:12)
  ld_centered
}

cat("Projecting all new DM samples using one matrix operation...\n")
dm_ld <- project_matrix_and_center_lda(new_dm_coef, dm_loadings_path,
                                       dm_mean_path, "dm")
cat("Projecting all new PA2R samples using one matrix operation...\n")
pa2r_ld <- project_matrix_and_center_lda(new_pa2r_coef, pa2r_loadings_path,
                                         pa2r_mean_path, "pa2r")
features_24 <- cbind(dm_ld, pa2r_ld)
if (ncol(features_24) != 24) stop("Expected 24 LDA features.")

cat("Reading and projecting the existing testing data...\n")
dm_testing <- read.csv("dm_testing.csv", stringsAsFactors = FALSE)
pa2r_testing <- read.csv("pa2r_testing.csv", stringsAsFactors = FALSE)
project_testing_samples <- function(testing_df, loadings_path, mean_rds_path, cell_name) {
  coef_mat <- as.matrix(testing_df[, coefficient_names, drop = FALSE])
  storage.mode(coef_mat) <- "double"
  ld_centered <- project_matrix_and_center_lda(coef_mat, loadings_path,
                                               mean_rds_path, cell_name)
  result <- data.frame(sample_name = testing_df$name,
                       species = testing_df$species,
                       family = testing_df$family,
                       weight = 0, stringsAsFactors = FALSE)
  for (j in 1:12) {
    result[[paste0(cell_name, "-LD", j)]] <- ld_centered[, j]
  }
  result
}
dm_testing_ld <- project_testing_samples(dm_testing, dm_loadings_path,
                                         dm_mean_path, "dm")
pa2r_testing_ld <- project_testing_samples(pa2r_testing, pa2r_loadings_path,
                                           pa2r_mean_path, "pa2r")

output_cols <- c("sample_name", "species", "family",
                 paste0("dm-LD", 1:12), paste0("pa2r-LD", 1:12), "weight")
dm_cols <- c("sample_name", "species", "family", paste0("dm-LD", 1:12), "weight")
pa2r_cols <- c("sample_name", paste0("pa2r-LD", 1:12))
dm_testing_ld <- dm_testing_ld[, dm_cols]
pa2r_testing_ld <- pa2r_testing_ld[, pa2r_cols]
combined_testing <- merge(dm_testing_ld, pa2r_testing_ld,
                          by = "sample_name", all = TRUE)

new_sample_rows <- data.frame(
  sample_name = valid_names,
  species = new_species_label,
  family = new_family_label,
  weight = 0,
  stringsAsFactors = FALSE
)
for (name in colnames(features_24)) {
  new_sample_rows[[name]] <- unname(features_24[, name])
}
new_sample_rows <- new_sample_rows[, output_cols]
combined_testing <- rbind(combined_testing, new_sample_rows)
combined_testing <- combined_testing[, output_cols]

if (!file.exists(base_training_path)) {
  stop(sprintf("Base training data file not found: %s", base_training_path))
}
base_data <- read.delim(base_training_path, header = TRUE,
                        stringsAsFactors = FALSE, check.names = FALSE)
base_weight <- suppressWarnings(as.numeric(base_data$weight))
if (any(is.na(base_weight))) {
  stop("Non-numeric weight values found in the base training data file.")
}
train_data <- base_data[base_weight == 1, output_cols, drop = FALSE]
cat(sprintf("Loaded %d training rows (weight = 1) from %s\n",
            nrow(train_data), base_training_path))
rownames(train_data) <- NULL
rownames(combined_testing) <- NULL
full_data <- rbind(train_data, combined_testing)
cat(sprintf("Writing %d training rows + %d testing/new rows (total %d) to %s\n",
            nrow(train_data), nrow(combined_testing), nrow(full_data), output_file))
write.table(full_data, file = output_file, sep = "\t", quote = FALSE,
            row.names = FALSE, col.names = TRUE)

# --- N-row raw feature export; the web layer appends predictions afterwards --
feature_csv <- Sys.getenv("FEATURE_CSV", "batch_efd_lda_features.csv")
feature_dir <- dirname(feature_csv)
if (!dir.exists(feature_dir)) {
  dir.create(feature_dir, recursive = TRUE, showWarnings = FALSE)
}
feature_export <- data.frame(
  sample_name = valid_names,
  species = new_species_label,
  family = new_family_label,
  stringsAsFactors = FALSE,
  check.names = FALSE
)
for (cell in c("dm", "pa2r")) {
  values <- if (cell == "dm") new_dm_coef else new_pa2r_coef
  for (j in seq_along(coefficient_names)) {
    feature_export[[paste0(cell, "_", coefficient_names[j])]] <- values[, j]
  }
}
for (name in colnames(features_24)) {
  feature_export[[name]] <- unname(features_24[, name])
}
if (ncol(feature_export) != 107 || nrow(feature_export) != length(valid_names)) {
  stop(sprintf("Unexpected feature-export dimensions: %d rows x %d columns.",
               nrow(feature_export), ncol(feature_export)))
}
write.csv(feature_export, file = feature_csv, row.names = FALSE)
cat(sprintf("Wrote %d rows of 80 normalised EFD + 24 LDA features to %s\n",
            nrow(feature_export), feature_csv))
cat("Done.\n")
