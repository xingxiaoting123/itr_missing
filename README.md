# itr_missing

Code for the paper **"Linear biosignatures for individualized treatment rules with missing baseline covariates"** (Xiaoting Xing and Thaddeus Tarpey).


This package contains the **actual functions used in the paper** together
with a short driver that runs one representative example end to end:

```
simulate (AR(1)) -> 50% MAR missingness -> impute -> fit each ITR learner
        -> assign treatment -> compute PCD and Value
```

It lets a reader run the core methodology on a simulated example. It does
**not** rerun the full 500-replicate Monte-Carlo study or the real-data
(EMBARC) analysis: the EMBARC data are obtained from the NIMH Data Archive
under a data-use agreement and are not redistributed here.

## Software

- R version 4.x (developed under R 4.3+)

Required R packages:
`MASS`, `dplyr`, `tidyr`, `mice`, `missForest`, `glmnet`, `randomForest`, `e1071`.

```r
install.packages(c("MASS","dplyr","tidyr","mice","missForest",
                   "glmnet","randomForest","e1071"))
```

ReMasker is optional. It additionally needs Python + PyTorch and is called
from R through `reticulate` using `impute_nn.py`. If PyTorch is not
available the example detects this automatically and simply skips ReMasker;
everything else still runs.

## Files

Driver / example:

- `reproduce_example.R` — runs one replicate (AR(1), 50% MAR) and prints
  PCD and Value for every ITR learner under no-missing, each single
  imputation, and multiple imputation.
- `missingness.R` — MCAR/MAR/MNAR missingness generator (from the driver).

Paper's own functions (used unchanged):

- `dat_gen_new_add_star_28Dec.R` — `generate_simulation_data()`: baseline
  covariates (AR(1) / equal / real covariance), potential outcomes,
  treatment assignment, and the optimal rule.
- `compute_c_star_value_star.R` — population-level c\* / value\* helper.
- `imputation_function_new_dat_updated_22Oct_addMAE.R` — imputation:
  complete case, mean, single, multiple (`mice`), MissForest, and ReMasker
  (`impute_nn.py`).
- `calculate_pcd_value*.R` — the ITR learners and value function for
  linear model, lasso, ridge, Naive Bayes, and random forest, each with a
  single-imputation version and a `_rubins2` version that pools multiple
  imputations by Rubin's rule.
- `impute_nn.py` — ReMasker (PyTorch), called via `reticulate` (optional).
- `check_imputation_accuracy.R` — imputation error of each method on
  simulated data with known truth (see "Corrections to the imputation code").

## To run

From within this folder:

```r
source("reproduce_example.R")
```

Output is a table of `PCD` (proportion of correct decisions vs the optimal
rule) and `Value` (estimated mean outcome under the estimated rule) for
each learner and imputation strategy.

## Notes

- The example setting (AR(1), p = 10, rho = 0.3, 50% MAR) is at the top of
  `reproduce_example.R`; change `cov_type`, `p`, `rho`, sample sizes, or
  `overall_missing` there to explore other settings from the paper. To run
  the correctly-specified, misspecified, and low-signal designs across many
  replicates, the same functions are looped over seeds (as in the full
  study); only one replicate is shown here for brevity.

## Corrections to the imputation code (30 November 2026)

Three problems were found in the imputation code and corrected. The version
before the corrections is kept under the git tag `simulations-as-first-run`.

1. **ReMasker (`impute_nn.py`).** The re-masked entries entered the loss but
   were not hidden from the model input, and truly missing entries were
   trained towards the column mean. The imputed values were therefore, in
   practice, the column means. Masked entries are now replaced in the input
   by a learnable mask token and the loss uses re-masked entries only.
   `remasker_pytorch_imputation()` now passes the covariates only (not the
   subject id, the outcome or the latent variable) and runs on the CPU.
2. **Single and multiple imputation.** Each incomplete covariate was regressed
   on all other covariates. With 100 training subjects and 40 or more
   covariates these regressions were close to unidentified. Each incomplete
   covariate is now predicted from the 10 covariates most correlated with it
   (`IMP_NPRED`); multiple imputation also uses the outcome, as before.
   Single imputation runs 10 chained iterations instead of 1.
3. **Random seeds.** See the next section.

4. **Same information for every imputation method.** All imputers now see the
   covariates X1 ... Xp only. Earlier, multiple imputation also used the
   outcome, and MissForest was given the outcome, the two potential-outcome
   columns (which encode the treatment arm) and the latent variable that
   drives MNAR missingness. Set `IMP_USE_OUTCOME=1` to let multiple imputation
   use the outcome again.
5. **Signal level.** `generate_simulation_data()` has a new argument
   `r2_target`: the outcome noise is set so that the outcome-model R-squared
   equals that value in each arm and in every setting. The main design uses
   0.9 (the first runs used a fixed noise standard deviation of about 0.31,
   which gave an R-squared near 0.99 at p = 40).

`check_imputation_accuracy.R` reports, on simulated data where the truth is
known, the mean absolute error of the imputed values (in covariate standard
deviations) and their correlation with the column means. For AR(1) with
rho = 0.5, p = 40, 100 subjects, 50% MAR and 2 replicates:

| Method | MAE before | MAE after | Correlation with column mean, before | after |
|---|---|---|---|---|
| Mean | 0.83 | 0.83 | 1.00 | 1.00 |
| MissForest | 0.76 | 0.76 | 0.41 | 0.40 |
| ReMasker | 0.83 | 0.82 | 1.00 | 0.57 |
| Single | 1.33 | 0.99 | 0.09 | 0.06 |
| Multiple (average of m) | 1.02 | 0.78 | 0.04 | 0.14 |

Results obtained with the earlier code (tag `simulations-as-first-run`) are
not comparable with results from this version. The simulation study is being
rerun with the corrected code.

## Note on random seeds

`mice_imputation()`, `missforest_imputation()` and
`calculate_pcd_value_rubins2_rf()` no longer reset R's random number
generator by default; the seed set by the calling script (here `set.seed(1)`
in `reproduce_example.R`) controls the whole replicate. Earlier versions of
these functions reset the generator to a fixed value on every call
(`seed = 123` for the two imputation functions, `seed = 1` for the random
forest), which made the random stream that follows them identical in every
replicate. The first simulation runs used those fixed
values; pass `seed = 123` / `seed = 1` explicitly to obtain that behaviour.
`oracle_pcd_mc()` still uses a fixed seed for its Monte Carlo approximation
but now restores the caller's random number state when it returns.

## Note on the real-data covariance setting

`generate_simulation_data(cov_type = "real")` reads `cortical_thickness_data.csv`,
derived from the EMBARC study. Those data are not redistributed here; they are
available from the NIMH Data Archive (Collection #2199) under a data use
agreement. The `"ar1"` and `"equal"` settings need no external data.
