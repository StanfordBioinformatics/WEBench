# WHY: Correct the rho computation: C0_off is already the correlation; no extra division by sqrt(v1).
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

data = np.load('/work/precomp.npz')
v1 = data['v1']
g1 = data['g1']
be1 = data['be1']

p = 48
sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

iu = data['iu']
iu0 = iu[0]
iu1 = iu[1]
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
C0_off = data['C0_off']  # This is the correlation of z1 (u)
Sgn = data['Sgn']
Sgn_off = Sgn[iu0, iu1]

rho_off = Sgn_off * C0_off  # correct correlation of X_i and X_k
print("rho_off min:", np.min(rho_off), "max:", np.max(rho_off))
print("Any |rho| > 1:", np.any(np.abs(rho_off) > 1.0))
print("Number of |rho| >= 0.9999:", np.sum(np.abs(rho_off) >= 0.9999))

# Now compute G_vec
def G_vec(a, b, rho):
    rho_clipped = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clipped**2)
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi_a_rb = norm.cdf((a - rho_clipped * b) / delta)
    Phi_b_ra = norm.cdf((b - rho_clipped * a) / delta)
    phi_a_rb = norm.pdf((a - rho_clipped * b) / delta)
    M00 = np.empty_like(rho_clipped)
    for i in range(len(rho_clipped)):
        cov = [[1, rho_clipped[i]], [rho_clipped[i], 1]]
        M00[i] = multivariate_normal.cdf([a[i], b[i]], mean=[0,0], cov=cov)
    M10 = phi_a * Phi_b_ra + rho_clipped * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clipped * phi_a * Phi_b_ra
    M11 = rho_clipped * M00 - rho_clipped * b * phi_b * Phi_a_rb - rho_clipped * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + b * M10 + a * M01 + a * b * M00
    return G

t0 = time.time()
G_off = G_vec(a_i, a_k, rho_off)
t1 = time.time()
print("Time to compute G for 1128 pairs:", t1 - t0)

Cov_h_off = sigma_i * sigma_k * (G_off - mu_i_marg * mu_k_marg)

Cov_h = np.diag(var_h_marg)
Cov_h[iu0, iu1] = Cov_h_off
Cov_h[iu1, iu0] = Cov_h_off

# Check if Cov_h is PSD
eigvals = np.linalg.eigvalsh(Cov_h)
print("Min eigenvalue of Cov_h:", np.min(eigvals))
if np.min(eigvals) < -1e-8:
    print("WARNING: Cov_h not PSD")

# Now compute v2_pred
W2 = data['W2']
v2 = data['v2']
v2_pred = np.sum((W2 @ Cov_h) * W2, axis=1)

diff = v2_pred - v2
rel_diff = diff / v2
print("Max absolute diff:", np.max(np.abs(diff)))
print("Max relative diff:", np.max(np.abs(rel_diff)))
print("Sum of squared diffs:", np.sum(diff**2))
print("v2 range: min", np.min(v2), "max", np.max(v2))
print("Fraction of variance explained?")
# Compare v2_pred with given v2: we want to see if Sigma0 yields exact v2 or if we need to optimize.
# If diff is small, then the given v2 is consistent with the diagonal assumption? Actually, v2 should be exactly matched by the true Sigma.
# But Sigma0 is just one solution; the true Sigma may not match v2 exactly if the true Sigma is not the one that satisfies the v1 constraints exactly? Wait, m1 and v1 are exact moments under the true mu, Sigma. So the true Sigma must satisfy v1 = diag(W1 Sigma W1^T). Since we have 48 equations and 78 unknowns, there is a 57-dimensional affine subspace of Sigma that satisfy v1. The true Sigma lies in that subspace. So for the true Sigma, v2_pred should match given v2 exactly. Our particular solution Sigma0 is one point in that affine subspace, but it does not necessarily match v2. The difference is due to off-diagonal components of Sigma that affect v2 but not v1. So we need to find a beta such that Sigma = Sigma0 + sum_k beta_k N_k also matches v2, or at least yields a Cov(h) that is consistent with the source network for the purpose of approximating the output error.
# Actually, the goal is to minimize the expected squared error between y and y' under the true distribution. The error depends on Cov(h) and also on the choice of U, V, b. To choose U, V optimally for a given Cov(h), we can do weighted SVD. But Cov(h) depends on beta. So we need to find beta that minimizes the error after optimal rank-12 approximation.
# However, we can also just set U, V to the SVD of W2 weighted by some metric, and hope the error is small. The gate is 0.08334, which is relatively generous. The SVD of W2 with diagonal weight (marginal variances) gave relative error ~0.446 (which is too high). But that was under diagonal Cov(h). The actual Cov(h) has off-diagonals that may change the error. But we can try to compute the true error for a candidate U,V and choose b to match mean.

# Let's first try to find a beta that makes v2_pred match v2 exactly. Since we have 96 equations for v2 and 57 free parameters, we might be able to match exactly (or close). Let's compute the gradient of v2_pred w.r.t beta and solve least squares.
