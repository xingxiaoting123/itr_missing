library(dplyr)
library(mice)

# 1. Function for Complete Case Analysis
# Corrected function for Complete Case Imputation
complete_case_imputation <- function(data) {
  # Identify outcome columns to skip during NA removal
  outcome_vars <- c("y_pbo", "y_drg")
  
  # Get all other column names
  other_vars <- setdiff(names(data), outcome_vars)
  
  # Remove rows with missing values in variables other than y_pbo and y_drg
  complete_rows <- complete.cases(data[, other_vars])
  imputed_data <- data[complete_rows, ]
  
  return(imputed_data)
}

# ---------------------------------------------------------------------
# Helpers for the regression-based imputers (added 30 Nov 2026)
#
# Data layout: subject, group, true_group, outcome, (y_drg, y_pbo,) X1 ... Xq.
# As in the earlier code, the LAST X column is the latent variable that drives
# MNAR missingness; it is never missing, is not imputed and is not used as a
# predictor.
#
# Each incomplete covariate is predicted from the N_PRED covariates most
# correlated with it (pairwise-complete absolute correlation). The earlier
# code regressed each incomplete covariate on ALL other covariates; with 100
# training subjects and 40 to 85 covariates those regressions were close to
# unidentified and the imputed values could fall far outside the data range.
# ---------------------------------------------------------------------
N_PRED <- as.integer(Sys.getenv("IMP_NPRED", "10"))   # predictors per incomplete covariate

# Same information for every imputation method (30 Nov 2026): the imputers see
# the covariates X1 ... Xp only. They do not see the outcome, the potential
# outcome columns, the treatment arm, or the latent variable that drives MNAR.
# Set IMP_USE_OUTCOME=1 to let multiple imputation also use the outcome
# (as in the earlier code); the other methods never use it.
IMP_USE_OUTCOME <- identical(Sys.getenv("IMP_USE_OUTCOME", "0"), "1")

feature_columns <- function(data) {
  xs <- grep("^X[0-9]+$", names(data), value = TRUE)
  xs <- xs[order(as.integer(sub("^X", "", xs)))]
  xs[-length(xs)]                                   # drop the latent (last) X column
}

make_topk_predictor_matrix <- function(data, n_pred = N_PRED, use_outcome = FALSE) {
  xs   <- feature_columns(data)
  pred <- matrix(0, ncol(data), ncol(data), dimnames = list(names(data), names(data)))
  incomplete <- xs[colSums(is.na(data[, xs, drop = FALSE])) > 0]
  if (length(incomplete) == 0) return(pred)
  cm <- suppressWarnings(abs(cor(data[, xs, drop = FALSE], use = "pairwise.complete.obs")))
  cm[!is.finite(cm)] <- 0
  for (v in incomplete) {
    cand <- setdiff(xs, v)
    top  <- cand[order(cm[v, cand], decreasing = TRUE)][seq_len(min(n_pred, length(cand)))]
    pred[v, top] <- 1
    if (use_outcome) pred[v, "outcome"] <- 1
  }
  pred
}

make_norm_method <- function(data, method = "norm") {
  meth <- setNames(rep("", ncol(data)), names(data))
  xs <- feature_columns(data)
  meth[xs[colSums(is.na(data[, xs, drop = FALSE])) > 0]] <- method
  meth
}

# 2. Single imputation: one stochastic regression imputation (mice, "norm").
#    Changed 30 Nov 2026: N_PRED predictors per covariate (see above) and 10
#    chained iterations instead of 1, because predictors can be incomplete.
#    The outcome is not used as a predictor, as before.
single_imputation <- function(data, maxit = 10, n_pred = N_PRED) {
  imp <- mice(data, m = 1, maxit = maxit, printFlag = FALSE,
              method = make_norm_method(data, "norm"),
              predictorMatrix = make_topk_predictor_matrix(data, n_pred, use_outcome = FALSE))
  complete(imp, action = 1)
}


# 3. Function for Mean Imputation
mean_imputation <- function(data) {
  # Replace missing values with the mean of each column
  imputed_data <- data %>%
    mutate(across(everything(), ~ifelse(is.na(.), mean(., na.rm = TRUE), .)))
  return(imputed_data)
}

# 4. Multiple imputation (m completed data sets; pooled by the *_rubins2 functions).
#    Changed 30 Nov 2026: N_PRED covariate predictors per incomplete covariate
#    (the outcome is no longer a predictor unless IMP_USE_OUTCOME=1), and mice's
#    Bayesian linear regression ("norm") for every dimension. The earlier code
#    used all covariates as predictors with a ridge constant of 1e-4.
#    seed = NA (default): do not reset R's random number generator, so the seed
#    set by the calling script governs every replicate.
mice_imputation <- function(data, m = 10, maxit = 20, seed = NA, n_pred = N_PRED) {
  imp <- mice(data, m = m, maxit = maxit, seed = seed, printFlag = FALSE,
              method = make_norm_method(data, "norm"),
              predictorMatrix = make_topk_predictor_matrix(data, n_pred, use_outcome = IMP_USE_OUTCOME))
  list(imputed_data = complete(imp, action = "long", include = TRUE),
       imputed_data_independent = lapply(seq_len(m), function(i) complete(imp, i)))
}


# Not used (kept from the earlier file).
mice.impute.ridge <- function(y, ry, x, ridge = 1e-4, ...) {
  x <- cbind(1, as.matrix(x))  # Add intercept
  xtx <- t(x[ry, ]) %*% x[ry, ]
  penalty <- ridge * diag(ncol(xtx))
  coef <- solve(xtx + penalty, t(x[ry, ]) %*% y[ry])
  yhat <- x[!ry, ] %*% coef
  yhat + rnorm(sum(!ry), 0, sqrt(var(y[ry] - x[ry, ] %*% coef)))
}


#5.mice imputation lasso norm

mice_imputation_lasso_norm <- function(data, m = 10, maxit = 50, seed = NA) {
  library(mice)
  
  # Get number of X columns (exclude the last one Xp used as latent)
  p <- length(grep("^X", colnames(data), value = TRUE))
  vars_to_impute <- c(paste0("X", 1:(p - 1)), "outcome")  # Exclude Xp
  
  # Build predictor matrix
  pred_matrix <- make.predictorMatrix(data)
  pred_matrix[, c("subject", "group", "true_group", paste0("X", p))] <- 0
  pred_matrix[c("subject", "group", "true_group", paste0("X", p)), ] <- 0
  
  # Set imputation methods
  meth <- make.method(data)
  meth[c("subject", "group", "true_group", paste0("X", p))] <- ""   # No imputation
  meth[paste0("X", 1:(p - 1))] <- "lasso.norm"                       # Lasso for predictors
  meth["outcome"] <- "norm"                                         # Standard for outcome
  
  # Run MICE with lasso imputation
  mice_result <- mice(
    data,
    m = m,
    maxit = maxit,
    method = meth,
    seed = seed,
    predictorMatrix = pred_matrix,
    printFlag = TRUE,
    lasso.norm.nfolds = 5,
    lasso.norm.makeX = TRUE# optional: reduce folds for faster CV
  )
  
  # Extract imputed datasets
  imputed_data_independent <- lapply(1:m, function(i) complete(mice_result, i))
  
  return(list(
    imputed_data = complete(mice_result, action = "long", include = TRUE),
    imputed_data_independent = imputed_data_independent
  ))
}


#####Below method no use########################################################################


# 5. Main Driver Function to Call the Appropriate Imputation Method
impute_missing_data <- function(data, method) {
  
  # Exclude specific columns that are not suitable for imputation (if necessary)
  columns_to_exclude <- c("subject", "group")
  imputation_data <- data
  
  # Select the imputation method
  if (method == "complete_case") {
    imputed_data <- complete_case_imputation(imputation_data)
    
  } else if (method == "single_imputation") {
    imputed_data <- single_imputation(imputation_data)
    
  } else if (method == "mean_imputation") {
    imputed_data <- mean_imputation(imputation_data)
    
  } else if (method == "mice_imputation") {
    imputed_data <- mice_imputation(imputation_data)
    
  } else {
    stop("Invalid method specified. Choose from 'complete_case', 'single_imputation', 'mean_imputation', or 'mice_imputation'.")
  }
  
  return(imputed_data)
}

# 6. MissForest Imputation
# seed = NULL (default): do not reset R's random number generator (see
# mice_imputation above). The simulations in the paper used seed = 123.
missforest_imputation <- function(data, maxiter = 10, ntree = 100, seed = NULL) {
  library(missForest)
  # Changed 30 Nov 2026: covariates X1 ... Xp only. The earlier code also passed
  # the outcome, the potential-outcome columns (which encode the arm) and the
  # latent MNAR variable to the forest.
  xs <- feature_columns(data)
  if (!is.null(seed)) set.seed(seed)
  imputed_result <- missForest(data[, xs, drop = FALSE], maxiter = maxiter, ntree = ntree, verbose = FALSE)
  data[, xs] <- imputed_result$ximp
  data
}

# 7. Autoencoder / ReMasker Imputation via PyTorch (Python) -- OPTIONAL.
# Loaded only if reticulate + impute_nn.py + PyTorch are available, so the
# rest of the workflow runs on machines without a Python/PyTorch setup.
.remasker_available <- FALSE
if (requireNamespace("reticulate", quietly = TRUE) && file.exists("impute_nn.py")) {
  .remasker_available <- tryCatch({
    reticulate::source_python("impute_nn.py"); TRUE
  }, error = function(e) {
    message("ReMasker/PyTorch not available; ReMasker imputation will be skipped. (",
            conditionMessage(e), ")"); FALSE
  })
}
autoencoder_pytorch_imputation <- function(data, epochs = 50L) {
  # Convert to data frame to ensure compatibility with Python
  data <- as.data.frame(data)
  
  # Call the Python function
  imputed_df <- impute_with_autoencoder(data, epochs = as.integer(epochs))
  
  # Convert back to R data frame
  imputed_df <- as.data.frame(imputed_df)
  
  return(imputed_df)
}

# 8. ReMasker (Transformer) Imputation via PyTorch
#    Changed 30 Nov 2026: uses the corrected impute_with_remasker() (see the
#    header of impute_nn.py); only the covariates X1 ... X(q-1) are passed
#    (not subject id, outcome or the latent variable); runs on the CPU; the
#    network seed is drawn from R's generator, so the replicate seed governs it.
remasker_pytorch_imputation <- function(data,
                                        epochs    = as.integer(Sys.getenv("REMASKER_EPOCHS", "300")),
                                        mask_prob = as.numeric(Sys.getenv("REMASKER_MASK", "0.3")),
                                        seed      = sample.int(.Machine$integer.max, 1)) {
  data <- as.data.frame(data)
  xs   <- feature_columns(data)
  out  <- impute_with_remasker(data[, xs, drop = FALSE],
                               epochs = as.integer(epochs), mask_prob = as.numeric(mask_prob),
                               seed = as.integer(seed), device = "cpu")
  data[, xs] <- as.data.frame(out)[, xs]
  data
}
