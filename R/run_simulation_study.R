library(tidyverse)
library(cmdstanr)
library(fs)
library(loo)
library(posterior)

# 1. Load Helper Functions
source("R/utils_fa.R")

# 2. Setup Directories
#    We use a specific output folder to keep the project clean
results_dir <- "output/results_FA_sim"
fs::dir_create(results_dir)

# 3. Compile Stan Models
#    'mod_uncon': The main factor analysis model (unconstrained)
#    'mod_cal':   The calibrator model for computing D(theta_hat)
#    (Ensure these files exist in your 'stan/' folder)
mod_uncon <- cmdstan_model("stan/fa_1factor_unconstained.stan")
mod_cal   <- cmdstan_model("stan/fa_1factor_cal_marginal_unified.stan")

# 4. Define Simulation Conditions
n_reps <- 100 # Adjust as needed (e.g., 2 for testing, 100 for full run)

conditions <- tidyr::expand_grid(
  lambda_scale   = c(0.3, 0.6, 0.9), 
  sigma_scale    = c(0.5, 1.0), 
  N              = c(400, 800), 
  identification = c("Unconstrained"),
  replicate      = 1:n_reps
)

# 5. Run Simulation Loop
#    We use pmap_dfr to iterate over conditions and bind results into one dataframe
results_all <- purrr::pmap_dfr(
  conditions,
  function(lambda_scale, sigma_scale, N, identification, replicate) {
    
    # A. Generate a deterministic seed for this specific replicate
    #    This ensures we can reproduce any specific run later
    seed_rep <- 10000 +
      1000 * round(10 * lambda_scale) +
      100 * round(10 * sigma_scale) +
      1 * N +
      ifelse(identification == "Unconstrained", 1, 2) * 10 +
      replicate
    
    # B. Create a unique filename tag for caching
    tag <- sprintf(
      "lambda%s_sigma%s_N%d_%s_rep%02d",
      format(lambda_scale, nsmall = 1),
      format(sigma_scale, nsmall = 1),
      N, identification, replicate
    )
    
    f_fit <- file.path(results_dir, paste0("fit_",     tag, ".rds"))
    f_idx <- file.path(results_dir, paste0("indices_", tag, ".rds"))
    
    # C. Check Cache: If results exist, load them (skip re-fitting)
    if (fs::file_exists(f_fit) && fs::file_exists(f_idx)) {
      message(paste("Loading cached:", tag))
      out <- readRDS(f_idx)
      return(out |>
               dplyr::mutate(
                 lambda_scale   = lambda_scale,
                 sigma_scale    = sigma_scale,
                 N              = N,
                 identification = identification,
                 replicate      = replicate
               ))
    }
    
    # D. Generate Data
    dat <- run_FA_condition(
      lambda_scale = lambda_scale, 
      N = N, 
      seed = seed_rep
    )
    # Note: run_FA_condition handles sigma_scale implicitly via fixed logic
    # If your function accepts sigma_scale explicitly, pass it here.
    
    # E. Fit Model (Catch errors to prevent crashing the whole loop)
    fit <- tryCatch({
      mod_uncon$sample(
        data = dat$data_free, 
        seed = seed_rep,
        chains = 4, 
        iter_warmup = 1000, 
        iter_sampling = 1000,
        parallel_chains = 4, 
        refresh = 0,          # Silence output
        output_dir = results_dir,
        adapt_delta = 0.95, 
        max_treedepth = 12
      )
    }, error = function(e) {
      warning(sprintf("Fit failed for %s: %s", tag, e$message))
      return(NULL)
    })
    
    if (is.null(fit)) return(tibble::tibble()) # Skip if fit failed
    
    # F. Compute Indices (DIC_pV, WAIC, etc.)
    out <- tryCatch({
      compute_indices(
        fit = fit, 
        Y_used = dat$Yc, 
        calibrator_model = mod_cal, 
        free_var = FALSE
      )
    }, error = function(e) {
      warning(sprintf("Indices failed for %s: %s", tag, e$message))
      return(NULL)
    })
    
    # G. Save Results
    #    We save the fit object (large) and the indices (small) separately
    saveRDS(fit, f_fit)
    if (!is.null(out)) saveRDS(out, f_idx)
    
    # Return the row with metadata attached
    out |>
      dplyr::mutate(
        lambda_scale   = lambda_scale,
        sigma_scale    = sigma_scale,
        N              = N,
        identification = identification,
        replicate      = replicate
      )
  }
)

# 6. Save Final Aggregated Results
saveRDS(results_all, "output/simulation_results_full.rds")
message("Simulation complete. Results saved to output/simulation_results_full.rds")