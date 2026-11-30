# =====================================================================
# check_imputation_accuracy.R
# Imputation accuracy on simulated data where the true values are known:
# mean absolute error (MAE) of the imputed values over the missing cells,
# in units of the covariate standard deviation, and the correlation between
# each method's imputed values and the column means.
#
# Purpose: to show that the imputers do different things. In particular the
# corrected ReMasker must not reproduce mean imputation (correlation with the
# column mean well below 1 and a smaller MAE when covariates are correlated).
#
# Run (from this folder):   Rscript check_imputation_accuracy.R [p] [rho] [nrep]
# Defaults: p = 40, rho = 0.5, nrep = 5. AR(1), 50% MAR, 50 subjects per arm.
# =====================================================================
suppressMessages({library(MASS); library(dplyr); library(mice); library(missForest)})
args <- commandArgs(trailingOnly = TRUE)
p    <- if (length(args) >= 1) as.integer(args[1]) else 40L
rho  <- if (length(args) >= 2) as.numeric(args[2]) else 0.5
nrep <- if (length(args) >= 3) as.integer(args[3]) else 5L
n_train <- 50; overall_missing <- 0.5
source("compute_c_star_value_star.R"); source("dat_gen_new_add_star_28Dec.R")
source("imputation_function_new_dat_updated_22Oct_addMAE.R"); source("missingness.R")

one <- function(rep) {
  set.seed(1000 + rep)
  beta1 <- matrix(rnorm(p + 1, -0.3, 5), ncol = 1); beta2 <- matrix(rnorm(p + 1, -0.3, 5), ncol = 1)
  full  <- generate_simulation_data(n = n_train, p = p + 1, rho = rho, cov_type = "ar1", beta1 = beta1, beta2 = beta2)$data
  dat <<- full; p <<- p                               # generate_missing_data() reads these globals
  mis <- generate_missing_data(dat, "MAR", overall_missing)
  xs  <- feature_columns(full); miss <- is.na(as.matrix(mis[, xs]))
  truth <- as.matrix(full[, xs]); sds <- apply(truth, 2, sd)
  colmean <- matrix(colMeans(as.matrix(mis[, xs]), na.rm = TRUE), nrow(mis), length(xs), byrow = TRUE)
  score <- function(imp, label, secs) {
    imp <- as.matrix(imp[, xs]); err <- abs(imp - truth) / matrix(sds, nrow(imp), length(xs), byrow = TRUE)
    data.frame(rep = rep, Method = label, MAE = mean(err[miss]),
               cor_with_colmean = suppressWarnings(cor(imp[miss], colmean[miss])),
               max_abs_z = max(abs((imp - colmean) / matrix(sds, nrow(imp), length(xs), byrow = TRUE))[miss]), seconds = secs)
  }
  timed <- function(expr) { t0 <- proc.time()[3]; v <- expr; list(v = v, s = as.numeric(proc.time()[3] - t0)) }
  out <- list()
  r <- timed(mean_imputation(mis));        out[[1]] <- score(r$v, "Mean", r$s)
  r <- timed(single_imputation(mis));      out[[2]] <- score(r$v, "Single", r$s)
  r <- timed(mice_imputation(mis));        mi <- Reduce(`+`, lapply(r$v$imputed_data_independent, function(d) as.matrix(d[, xs]))) / length(r$v$imputed_data_independent)
  out[[3]] <- score(as.data.frame(mi), "Multiple (average of m)", r$s)
  r <- timed(suppressWarnings(missforest_imputation(mis))); out[[4]] <- score(r$v, "MissForest", r$s)
  if (isTRUE(.remasker_available)) { r <- timed(remasker_pytorch_imputation(mis)); out[[5]] <- score(r$v, "ReMasker", r$s) }
  cat(sprintf("replicate %d: %.0f%% of covariate cells missing\n", rep, 100 * mean(miss)))
  do.call(rbind, out)
}
res <- do.call(rbind, lapply(seq_len(nrep), function(i) { sink(nullfile()); on.exit(sink()); one(i) }))
cat(sprintf("\nImputation accuracy, AR(1) rho = %.1f, p = %d, %d subjects, 50%% MAR, %d replicates\n", rho, p, 2 * n_train, nrep))
print(as.data.frame(res %>% group_by(Method) %>%
  summarise(MAE_in_SD = round(mean(MAE), 3), cor_with_column_mean = round(mean(cor_with_colmean), 3),
            largest_imputed_z = round(max(max_abs_z), 1), seconds = round(mean(seconds), 1), .groups = "drop")), row.names = FALSE)
cat("\nMean imputation has cor_with_column_mean = 1 by construction (it is the column mean).\n")
