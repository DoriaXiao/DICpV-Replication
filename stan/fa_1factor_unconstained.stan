// One-factor FA (unit-variance identification; all loadings free)
// Mirrors constrained model except Var(eta)=1 and no marker.
// Preserves ±lambda reflection invariance for DIC_pV stress tests.

data {
  int<lower=1> N;           // persons
  int<lower=2> J;           // items
  matrix[N, J] Y;           // columns centered & scaled to unit SD
}

parameters {
  vector[J] alpha;           // intercepts
  vector[J] lambda;          // all loadings free (sign-symmetric)
  vector[J] log_sigma;       // residual SDs on log-scale
  vector[N] eta;             // factor scores; Var(eta)=1
}

transformed parameters {
  real<lower=0> sigma_floor = 0.10;               // same floor as constrained
  vector<lower=0>[J] sigma = sigma_floor + exp(log_sigma);
}

model {
  // Priors (matched to constrained model for fairness)
  alpha     ~ normal(0, 1);
  lambda    ~ normal(0, 1.0);                     // symmetric → allows ± modes
  log_sigma ~ normal(log(0.6), 0.25);
  eta       ~ normal(0, 1);                       // fixes Var(eta)=1

  // Likelihood (conditional on eta)
  for (j in 1:J) {
    vector[N] mu_j = alpha[j] + lambda[j] * eta;
    Y[, j] ~ normal(mu_j, sigma[j]);
  }
}

generated quantities {
  // Conditional and marginal log-likelihoods + deviances
  vector[N] ll_point;
  real      deviance;

  vector[N] ll_point_marg;
  real      deviance_marg;

  // Conditional
  {
    real total = 0;
    for (i in 1:N) {
      real lli = 0;
      for (j in 1:J)
        lli += normal_lpdf(Y[i, j] | alpha[j] + lambda[j] * eta[i], sigma[j]);
      ll_point[i] = lli;
      total += lli;
    }
    deviance = -2 * total;
  }

  // Marginal over eta: y_i ~ MVN(alpha, lambda*lambda' + diag(sigma^2))
  {
    matrix[J, J] Sigma_y =
      (lambda * lambda') + diag_matrix(square(sigma));
    matrix[J, J] L = cholesky_decompose(Sigma_y);
    real total = 0;
    for (i in 1:N) {
      ll_point_marg[i] =
        multi_normal_cholesky_lpdf(to_vector(Y[i]) | alpha, L);
      total += ll_point_marg[i];
    }
    deviance_marg = -2 * total;
  }
}
