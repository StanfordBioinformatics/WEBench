# WHY: Run Gauss-Newton with analytic Jacobian to minimize v2 residual and track tail sum.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import sqrtm
import time

# Load data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']
delta_rho = data['delta_rho']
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
q = data['q'].item()
p = 48
num_beta = delta_rho.shape[0]

# Precomputed constants
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k
W2_i = W2[:, iu0]
W2_k = W2[:, iu1]
coeff = sigma_prod[None, :] * W2_i * W2_k  # (96, 1128)

# D matrix for tail sum
g2 = np.load('/work/precomp.npz')['g2']
D = (g2**2) / v2
Dsqrt = np.sqrt(D)

def compute_v2_and_M00(rho):
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clip**2)
    Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
    M00 = np.empty(len(rho_clip))
    for idx in range(len(rho_clip)):
        cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
    M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    Cov_h_off = sigma_prod * (G - mu_prod)
    v2_diag = (W2**2) @ var_h_marg
    v2_off = 2 * np.sum(coeff * (G - mu_prod), axis=1)
    v2_pred = v2_diag + v2_off
    return v2_pred, M00, G, Cov_h_off

def compute_tail_sum(Cov_h_off):
    Cov_h = np.diag(var_h_marg)
    Cov_h[iu0, iu1] = Cov_h_off
    Cov_h[iu1, iu0] = Cov_h_off
    # Project to PSD
    w, V = np.linalg.eigh(Cov_h)
    if np.min(w) < -1e-8:
        w = np.maximum(w, 0)
        Cov_h = V @ np.diag(w) @ V.T
    # Compute sqrt
    try:
        L = np.linalg.cholesky(Cov_h)
    except:
        L = sqrtm(Cov_h).real
    M = Dsqrt[:, None] * (W2 @ L)
    _, S, _ = np.linalg.svd(M, full_matrices=False)
    tail = np.sum(S[12:]**2)
    return tail

# Initial beta
beta = np.zeros(num_beta)
best_beta = beta.copy()
best_tail = np.inf

for it in range(100):
    t0 = time.time()
    rho = base_rho + delta_rho.T @ beta
    v2_pred, M00, G, Cov_h_off = compute_v2_and_M00(rho)
    residual = v2_pred - v2
    res_norm = np.linalg.norm(residual)
    tail = compute_tail_sum(Cov_h_off)
    denom = np.sum(g2**2)
    error_est = tail / denom
    if tail < best_tail:
        best_tail = tail
        best_beta = beta.copy()
    print(f"Iter {it}: res_norm={res_norm:.6f}, tail={tail:.4f}, error_est={error_est:.6f}, best_tail={best_tail:.4f}")
    if res_norm < 1e-6:
        print("Converged!")
        break
    # Jacobian
    weighted_coeff = coeff * M00[None, :]  # (96, 1128)
    J = 2.0 * weighted_coeff @ delta_rho.T  # (96, num_beta)
    # Gauss-Newton step with damping
    A = J.T @ J
    g = J.T @ residual
    # Add small regularization for stability
    lambda_reg = 1e-4 * np.trace(A) / num_beta
    step = np.linalg.solve(A + lambda_reg * np.eye(num_beta), -g)
    # Line search
    alpha = 1.0
    beta_new = beta + alpha * step
    rho_new = base_rho + delta_rho.T @ beta_new
    v2_new, _, _, _ = compute_v2_and_M00(rho_new)
    res_new = v2_new - v2
    res_new_norm = np.linalg.norm(res_new)
    while res_new_norm > res_norm and alpha > 1e-4:
        alpha *= 0.5
        beta_new = beta + alpha * step
        rho_new = base_rho + delta_rho.T @ beta_new
        v2_new, _, _, _ = compute_v2_and_M00(rho_new)
        res_new = v2_new - v2
        res_new_norm = np.linalg.norm(res_new)
    if alpha > 1e-4:
        beta = beta_new
        print(f"  Step accepted, alpha={alpha:.6f}")
    else:
        print("  Line search failed, stopping.")
        break
    t1 = time.time()
    print(f"  Time: {t1-t0:.2f}s")

# Save best beta
np.savez('/work/beta_best.npz', beta=best_beta)
print("Best beta saved.")
