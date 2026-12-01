# WHY: Implement function to compute v2_pred(beta) efficiently and test optimization with least_squares.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
import time

# Load optimization data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']  # (1128,)
delta_rho = data['delta_rho']  # (57, 1128)
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
var_h_marg = data['var_h_marg']
W2 = data['W2']
v2 = data['v2']
iu0 = data['iu0']
iu1 = data['iu1']
p = data['p'].item()
q = data['q'].item()

num_beta = delta_rho.shape[0]

# Precompute constant terms for G formula
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

def v2_pred_from_beta(beta):
    # Compute rho for each pair
    rho = base_rho + delta_rho.T @ beta  # (1128,)
    # Clip rho to valid range
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clip**2)
    
    # Terms that depend on rho
    Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
    
    # M00: bivariate normal CDF
    M00 = np.empty_like(rho_clip)
    for idx in range(len(rho_clip)):
        cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    
    M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
    M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    
    Cov_h_off = sigma_prod * (G - mu_prod)
    
    # Build full Cov_h (48x48) - we only need diag of W2 @ Cov_h @ W2.T
    # Compute v2_pred = diag(W2 @ Cov_h @ W2.T)
    # We can compute it without building full Cov_h:
    # For each output j, v2_pred[j] = sum_i W2[j,i]^2 Var_h[i] + 2 * sum_{i<k} W2[j,i] W2[j,k] Cov_h[i,k]
    # Precompute the off-diagonal part:
    # v2_pred = (W2**2) @ var_h_marg + 2 * sum_{i<k} W2[:,i] * W2[:,k] * Cov_h_off[iu index]
    # We can vectorize:
    v2_diag = (W2**2) @ var_h_marg  # (96,)
    # For off-diagonals, we have pairs (i,k) mapped to iu0, iu1.
    W2_i = W2[:, iu0]  # (96, 1128)
    W2_k = W2[:, iu1]  # (96, 1128)
    v2_off = 2 * np.sum(W2_i * W2_k * Cov_h_off[None, :], axis=1)  # (96,)
    v2_pred = v2_diag + v2_off
    return v2_pred

# Test at beta=0
t0 = time.time()
v2_pred_0 = v2_pred_from_beta(np.zeros(num_beta))
t1 = time.time()
print("Time for one evaluation:", t1 - t0)
residual_0 = v2_pred_0 - v2
print("Initial residual norm:", np.linalg.norm(residual_0))
print("Initial max abs residual:", np.max(np.abs(residual_0)))

# Run least_squares for a few iterations
def fun(beta):
    return v2_pred_from_beta(beta) - v2

# Use a smaller number of iterations to start
t0 = time.time()
res = least_squares(fun, np.zeros(num_beta), method='lm', max_nfev=100, verbose=2)
t1 = time.time()
print("Optimization time:", t1 - t0)
print("Final residual norm:", np.linalg.norm(res.fun))
print("Final max abs residual:", np.max(np.abs(res.fun)))
