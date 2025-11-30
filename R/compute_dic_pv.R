#' Compute Variance-Based DIC (DIC_pV)
#'
#' @param log_lik An S x N matrix of pointwise log-likelihoods.
#' @return A list containing DIC_pV, p_V (penalty), and E_D (mean deviance).
compute_dic_pv <- function(log_lik) {
  deviance_draws <- -2 * rowSums(log_lik)
  E_D <- mean(deviance_draws)
  p_V <- var(deviance_draws)
  dic_pv <- E_D + p_V
  return(list(DIC_pV = dic_pv, p_V = p_V, E_D = E_D))
}