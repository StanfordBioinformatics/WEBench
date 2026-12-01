# WHY: Compute the marginal mean and variance of h analytically, and check consistency with m2 and v2.
import numpy as np
from scipy.stats import norm

W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']

# For each i, h_i = relu( a_i * s_i + b_i ) where a_i = g1_i, b_i = be1_i? Actually:
# h = relu( g1 * (z1 - m1)/sqrt(v1) + be1 )
# Let s_i = (z1_i - m1_i)/sqrt(v1_i) ~ N(0,1) marginally.
# Then h_i = relu( g1_i * s_i + be1_i ). So a_i = g1_i, b_i = be1_i.
a = g1
b = be1

# Mean and variance of relu(a*s + b) for s ~ N(0,1)
# t = a*s + b ~ N(b, a^2)
# E[relu(t)] = b * Phi(b/a) + a * phi(b/a)
# E[relu(t)^2] = (b^2 + a^2) * Phi(b/a) + a * b * phi(b/a) ? Let's derive.
# Actually, known: if X ~ N(mu, sigma^2), then E[relu(X)] = mu * Phi(mu/sigma) + sigma * phi(mu/sigma)
# E[relu(X)^2] = (mu^2 + sigma^2) * Phi(mu/sigma) + mu * sigma * phi(mu/sigma)
# Here mu = b, sigma = a.
def relu_moments(mu, sigma):
    # mu, sigma can be vectors
    alpha = mu / sigma
    Phi = norm.cdf(alpha)
    phi = norm.pdf(alpha)
    E = mu * Phi + sigma * phi
    E2 = (mu**2 + sigma**2) * Phi + mu * sigma * phi
    var = E2 - E**2
    return E, var

Eh_analytic, Varh_analytic = relu_moments(b, a)
print("Analytic E[h]: min={:.6g}, max={:.6g}, mean={:.6g}".format(Eh_analytic.min(), Eh_analytic.max(), Eh_analytic.mean()))
print("Analytic Var[h]: min={:.6g}, max={:.6g}, mean={:.6g}".format(Varh_analytic.min(), Varh_analytic.max(), Varh_analytic.mean()))

# Now compute E[h] implied by m2: m2 = W2 @ Eh + b2 => W2 @ Eh = m2 - b2
# Solve least squares for Eh:
rhs = m2 - b2
# W2 is 96x48, we can solve using pseudo-inverse
Eh_from_m2, residuals, rank, s = np.linalg.lstsq(W2, rhs, rcond=None)
print("E[h] from m2: min={:.6g}, max={:.6g}, mean={:.6g}".format(Eh_from_m2.min(), Eh_from_m2.max(), Eh_from_m2.mean()))
print("Difference between analytic and m2-based E[h]: max abs = {:.6g}".format(np.abs(Eh_analytic - Eh_from_m2).max()))

# Now check if diagonal Cov(h) matches v2:
# v2_j = W2_j Cov(h) W2_j^T. If Cov(h) = diag(Varh), then v2_pred = sum_k W2[j,k]^2 * Varh[k]
v2_pred_diag = (W2**2) @ Varh_analytic
print("v2 from diagonal Cov(h): min={:.6g}, max={:.6g}, mean={:.6g}".format(v2_pred_diag.min(), v2_pred_diag.max(), v2_pred_diag.mean()))
print("Actual v2: min={:.6g}, max={:.6g}, mean={:.6g}".format(v2.min(), v2.max(), v2.mean()))
print("Max relative difference: {:.6g}".format(np.abs(v2_pred_diag - v2).max() / v2.max()))
# Also check correlation: if off-diagonals are zero, the prediction should be exact? Let's see.
