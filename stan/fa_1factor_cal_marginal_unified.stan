// fa_1factor_cal_marginal_unified.stan
functions {
  matrix build_Sigma_y(real sd_eta, vector lambda, vector sigma) {
    return (sd_eta * sd_eta) * (lambda * lambda') + diag_matrix(sigma .* sigma);
  }
}
data {
  int<lower=1> N;
  int<lower=1> J;
  matrix[N, J] Y;                 // use the same Y fitted on (e.g., Yc)
  real<lower=0> sd_eta_bar;       // set to posterior mean, or 1 if unit-variance
  vector[J] alpha_bar;
  vector[J] lambda_bar;
  vector<lower=0>[J] sigma_bar;
}
parameters {}
model {}
generated quantities {
  vector[N] log_lik;
  real deviance;
  matrix[J,J] Sigma_y = build_Sigma_y(sd_eta_bar, lambda_bar, sigma_bar);
  matrix[J,J] L = cholesky_decompose(Sigma_y);
  real tot = 0;
  for (i in 1:N) {
    log_lik[i] = multi_normal_cholesky_lpdf(to_vector(Y[i]) | alpha_bar, L);
    tot += log_lik[i];
  }
  deviance = -2 * tot;
}
