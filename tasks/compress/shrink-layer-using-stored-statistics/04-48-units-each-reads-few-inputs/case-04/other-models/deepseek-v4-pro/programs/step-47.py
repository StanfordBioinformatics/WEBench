# WHY: Implement analytic Jacobian for v2_pred w.r.t beta and use it for optimization.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import sqrtm
import time

# Load data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']
delta_rho = data['delta_rho']  # (num_beta, num_pairs)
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
num_beta = delta_rho.shape[0]
num_pairs = len(a_i)

phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

# Precompute W2_i * W2_k * sigma_prod for each output and pair
W2_i = W2[:, iu0]  # (96, num_pairs)
W2_k = W2[:, iu1]  # (96, num_pairs)
coeff = sigma_prod[None, :] * W2_i * W2_k  # (96, num_pairs)

def compute_v2_and_M00(rho):
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clip**2)
    Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
    M00 = np.empty(num_pairs)
    for idx in range(num_pairs):
        cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
    M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    Cov_h_off = sigma_prod * (G - mu_prod)
    v2_diag = (W2**2) @ var_h_marg
    v2_off = 2 * np.sum(coeff * (G - mu_prod), axis=1)  # since Cov_h_off = sigma_prod * (G - mu_prod)
    v2_pred = v2_diag + v2_off
    return v2_pred, M00, G

def fun_and_jac(beta):
    rho = base_rho + delta_rho.T @ beta
    v2_pred, M00, G = compute_v2_and_M00(rho)
    residual = v2_pred - v2
    # Jacobian: d(v2_pred)/d(beta) = 2 * coeff @ (dG/drho * d(rho)/d(beta))^T ?
    # d(v2_pred)_j / d(beta)_m = 2 * sum_pairs coeff_j,p * (dG/drho)_p * delta_rho_m,p
    # So J = 2 * coeff * diag(M00) @ delta_rho^T? Actually (dG/drho)_p = M00_p.
    # J[j, m] = 2 * sum_p coeff[j,p] * M00[p] * delta_rho[m,p]
    # So J = 2 * (coeff * M00[None, :]) @ delta_rho.T
    weighted_coeff = coeff * M00[None, :]  # (96, num_pairs)
    J = 2.0 * weighted_coeff @ delta_rho.T  # (96, num_beta)
    return residual, J

# Test at beta=0
beta0 = np.zeros(num_beta)
res0, J0 = fun_and_jac(beta0)
print("Residual norm at beta=0:", np.linalg.norm(res0))
print("Jacobian shape:", J0.shape)
print("Max Jacobian element:", np.max(np.abs(J0)))

# Check against finite difference for a few columns
eps = 1e-6
for k in [0, 1, 2]:
    beta_pert = beta0.copy()
    beta_pert[k] = eps
    v2_pert, _, _ = compute_v2_and_M00(base_rho + delta_rho.T @ beta_pert)
    J_fd = (v2_pert - (res0 + v2)) / eps  # res0 + v2 = v2_pred at beta0
    print(f"Column {k}: analytic norm={np.linalg.norm(J0[:,k])}, FD norm={np.linalg.norm(J_fd)}, diff={np.max(np.abs(J0[:,k] - J_fd))}")
