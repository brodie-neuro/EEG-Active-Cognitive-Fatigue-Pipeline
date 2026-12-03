# Compare two ERP processing versions with the H3 random-intercept model.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 1L && args[[1]] %in% c("-h", "--help")) {
  cat("Rscript H3_erp_ica_sensitivity.R BASELINE_CSV SENSITIVITY_RUN [BLOCK1 BLOCK2]\n")
  quit(save = "no")
}
if (!(length(args) %in% c(2L, 4L))) {
  stop("Provide the baseline CSV and sensitivity run, optionally followed by the two block numbers.")
}
blocks <- if (length(args) == 4L) as.integer(args[3:4]) else c(1L, 5L)
if (anyNA(blocks) || anyDuplicated(blocks)) {
  stop("Provide two distinct block numbers.")
}
run <- normalizePath(args[[2]], mustWork = TRUE)
baseline <- read.csv(args[[1]], stringsAsFactors = FALSE)
ica <- read.csv(file.path(run, "p3b_features.csv"), stringsAsFactors = FALSE)
if (!"qc_pass" %in% names(ica)) stop("The ICA feature table must include qc_pass.")
ica <- ica[tolower(as.character(ica$qc_pass)) %in% "true", , drop = FALSE]

complete_pairs <- function(data) {
  if (!all(c("subject", "block", "p3b_amp_uV") %in% names(data))) {
    stop("Each feature table must contain subject, block and p3b_amp_uV.")
  }
  data <- data[data$block %in% blocks & is.finite(data$p3b_amp_uV), , drop = FALSE]
  if (anyDuplicated(data[c("subject", "block")])) {
    stop("Each participant must have at most one feature row per block.")
  }
  counts <- table(data$subject)
  data[data$subject %in% names(counts[counts == length(blocks)]), , drop = FALSE]
}

baseline <- complete_pairs(baseline)
ica <- complete_pairs(ica)
matched <- sort(intersect(baseline$subject, ica$subject))
if (length(matched) < 2L) stop("At least two complete matched participants are required.")
engine <- if (requireNamespace("lmerTest", quietly = TRUE)) "lmerTest" else "nlme"
if (!requireNamespace(engine, quietly = TRUE)) {
  stop("Install lmerTest or nlme for the random-intercept model.")
}

fit_h3 <- function(label, data) {
  data <- data[data$subject %in% matched, , drop = FALSE]
  data$Block <- factor(data$block, levels = blocks)
  data$participant_id <- factor(data$subject)
  if (engine == "lmerTest") {
    fit <- lmerTest::lmer(p3b_amp_uV ~ Block + (1 | participant_id), data = data)
    b <- summary(fit)$coefficients[2, ]
    estimate <- unname(b["Estimate"])
    se <- unname(b["Std. Error"])
    df <- unname(b["df"])
    t <- unname(b["t value"])
    p <- unname(b["Pr(>|t|)"])
  } else {
    fit <- nlme::lme(p3b_amp_uV ~ Block, random = ~1 | participant_id, data = data)
    b <- summary(fit)$tTable[2, ]
    estimate <- unname(b["Value"])
    se <- unname(b["Std.Error"])
    df <- unname(b["DF"])
    t <- unname(b["t-value"])
    p <- unname(b["p-value"])
  }
  margin <- qt(.975, df) * se
  data.frame(
    analysis = label, engine = engine, n = length(matched),
    earlier_block = blocks[[1]], later_block = blocks[[2]],
    later_minus_earlier_uV = estimate, ci_low_uV = estimate - margin,
    ci_high_uV = estimate + margin, df = df, t = t, two_sided_p = p,
    directional_decline_p = if (estimate < 0) p / 2 else 1 - p / 2,
    paired_t_to_d = t / sqrt(df)
  )
}

results <- rbind(fit_h3("baseline", baseline), fit_h3("ocular_ica", ica))
directory <- tempfile("h3-lmm-", tmpdir = run)
if (!dir.create(directory)) stop("Could not reserve a new H3 comparison directory.")
write.csv(results, file.path(directory, "mixed_model_comparison.csv"), row.names = FALSE)
write.csv(data.frame(subject = matched), file.path(directory, "matched_participants.csv"), row.names = FALSE)
print(results, row.names = FALSE)
cat("Matched mixed-model results:", directory, "\n")
