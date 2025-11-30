library(posterior)
library(loo)
library(dplyr)

#' Generate Data for Factor Analysis Simulation
#'
#' Simulates a dataset for a one-factor model based on the loading scale and sample size.
#'
#' @param lambda_scale Scaling factor for the factor loadings (0.3, 0.6, or 0.9).
#' @param N Sample size (number of individuals).
#' @param J Number of items (default = 6).
#' @param seed Random seed for reproducibility.
#'
#' @return A list containing:
#'   - Yc: Centered data matrix (N x J).
#'   - data_free: Data list for the unconstrained Stan model.
#'   - data_mark: Data list for the marker-variable (constrained) Stan model.
#'   - lambda_scale: The input scaling factor.
run_FA_condition <- function(lambda_scale = 0.6, N = 600, J = 6, seed = 1) {
  set.seed(seed)
  
  # True parameters
  alpha_true  <- rep(0, J)
  lambda_true <- lambda_scale * c(0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
  sd_eta_true <- 1.2
  sigma_true  <- rep(0.5, J)
  
  # Simulate Latent Factor
  eta <- rnorm(N, 0, sd_eta_true)
  
  # Simulate Observed Data
  Y <- sapply(1:J, function(j) {
    alpha_true[j] + lambda_true[j] * eta + rnorm(N, 0, sigma_true[j])
  })
  colnames(Y) <- paste0("y", 1:J)
  
  # Center the data
  Yc <- scale(Y, center = TRUE, scale = FALSE)
  
  # Prepare Data Lists for Stan
  j_anchor <- 1L
  idx_free <- setdiff(seq_len(J), j_anchor)
  
  # List for Unconstrained Model (Symmetric Prior)
  data_free <- list(N = N, J = J, Y = Yc)
  
  # List for Marker-Variable Model (Constraint Identification)
  data_mark <- list(
    N = N, J = J, Y = Yc,
    j_anchor = j_anchor, 
    K_free = length(idx_free), 
    idx_free = idx_free
  )
  
  list(Yc = Yc, data_free = data_free, data_mark = data_mark, lambda_scale = lambda_scale)
}


#' Compute Information Criteria (DIC, WAIC, LOO)
#'
#' Extracts marginal deviance, calculates variances, and calls a calibrator model
#' to compute the plug-in deviance for classical DIC.
#'
#' @param fit A CmdStanMCMC object (the fitted model).
#' @param Y_used The data matrix used for fitting (N x J).
#' @param calibrator_model A CmdStanModel object compiled from 
#'        'fa_1factor_cal_marginal_unified.stan'. Used to compute D(theta_hat).
#' @param free_var Logical. If TRUE, extracts 'sd_eta' from posterior. 
#'        If FALSE (default), assumes sd_eta = 1 (fixed variance).
#'
#' @return A tibble with metrics: Dbar, Var(D), pD_plug, DIC_plug, DIC_pV, DIC_pV2,
#'         WAIC_marg, LOO_marg, etc.
compute_indices <- function(fit, Y_used, calibrator_model, free_var = FALSE) {
  
  # 1. Extract Marginal Deviance Draws
  #    Ensure your Stan model has a 'generated quantity' named 'deviance_marg'
  dr_dev <- posterior::as_draws_df(fit$draws("deviance_marg"))
  Dbar   <- mean(dr_dev$deviance_marg)
  VarD   <- stats::var(dr_dev$deviance_marg)
  
  # 2. Compute Conditional WAIC/LOO (Diagnostic only)
  #    Based on 'll_point' (conditional log-likelihood)
  dr_ll   <- posterior::as_draws_df(fit$draws("ll_point"))
  ll_mat  <- as.matrix(dr_ll[, grep("^ll_point\\[", names(dr_ll))])
  waic_c  <- loo::waic(ll_mat)
  loo_c   <- loo::loo(ll_mat)
  
  # 3. Compute Marginal WAIC/LOO (Primary Comparison)
  #    Based on 'll_point_marg' (marginal log-likelihood)
  dr_llm  <- posterior::as_draws_df(fit$draws("ll_point_marg"))
  llm_mat <- as.matrix(dr_llm[, grep("^ll_point_marg\\[", names(dr_llm))])
  waic_m  <- loo::waic(llm_mat)
  loo_m   <- loo::loo(llm_mat)
  
  # 4. Prepare Posterior Means for Plug-in Deviance
  vars <- c("alpha", "lambda", "sigma")
  if (free_var) vars <- c(vars, "sd_eta")
  
  summ <- posterior::summarise_draws(fit$draws(vars), "mean")
  getm <- function(nm) summ$mean[match(nm, summ$variable)]
  
  J <- ncol(Y_used)
  alpha_bar  <- sapply(1:J, function(j) getm(sprintf("alpha[%d]", j)))
  lambda_bar <- sapply(1:J, function(j) getm(sprintf("lambda[%d]", j)))
  sigma_bar  <- sapply(1:J, function(j) getm(sprintf("sigma[%d]", j)))
  sd_eta_bar <- if (free_var) getm("sd_eta") else 1
  
  # 5. Call Calibrator Model to get D(theta_hat)
  #    This runs a single fixed-param iteration to compute the deviance at the means
  fa_cal <- calibrator_model$sample(
    data = list(
      N = nrow(Y_used), 
      J = ncol(Y_used), 
      Y = Y_used,
      sd_eta_bar = sd_eta_bar,
      alpha_bar  = alpha_bar, 
      lambda_bar = lambda_bar, 
      sigma_bar  = sigma_bar
    ),
    fixed_param = TRUE, 
    chains = 1, 
    iter_sampling = 1, 
    seed = 123,
    refresh = 0
  )
  
  # Extract plug-in deviance
  Dhat_marg <- posterior::as_draws_df(fa_cal$draws("deviance"))$deviance[1]
  
  # 6. Calculate Indices
  pD_plug  <- Dbar - Dhat_marg
  DIC_plug <- Dbar + pD_plug         # Classical DIC
  DIC_pV   <- Dbar + VarD            # Proposed Variance-Based DIC
  DIC_pV2  <- Dhat_marg + 2 * VarD   # Hybrid / Gelman's DIC
  khat     <- max(loo_m$diagnostics$pareto_k)
  
  # Return results
  tibble::tibble(
    metric = c("Dbar", "Var(D)", "pD_plug", "DIC_plug", "DIC_pV", "DIC_pV2",
               "WAIC_cond", "WAIC_marg", "LOO_cond", "LOO_marg", "PSIS_khat_max"),
    value  = c(Dbar, VarD, pD_plug, DIC_plug, DIC_pV, DIC_pV2,
               waic_c$estimates["waic", "Estimate"],
               waic_m$estimates["waic", "Estimate"],
               loo_c$estimates["looic", "Estimate"],
               loo_m$estimates["looic", "Estimate"],
               khat)
  )
}