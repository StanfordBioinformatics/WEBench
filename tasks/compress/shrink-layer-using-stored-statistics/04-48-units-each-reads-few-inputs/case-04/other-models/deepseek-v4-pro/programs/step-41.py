# WHY: Compute the Jacobian of v2_pred w.r.t beta at beta=0 using finite differences and solve for beta.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
import time

# Load optimization data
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
p = data['p'].item()
q = data['q'].item()

num_beta = delta_rho.shape[0]
phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k

def v2_pred_from_rho(rho):
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    delta = np.sqrt(1 - rho_clip**2)
    Phi_a_rb = norm.cdf((a_i - rho_clip * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clip * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clip * a_k) / delta)
    M00 = np.empty_like(rho_clip)
    for idx in range(len(rho_clip)):
        cov = [[1, rho_clip[idx]], [rho_clip[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    M10 = phi_a * Phi_b_ra + rho_clip * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clip * phi_a * Phi_b_ra
    M11 = rho_clip * M00 - rho_clip * a_k * phi_b * Phi_a_rb - rho_clip * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    Cov_h_off = sigma_prod * (G - mu_prod)
    W2_i = W2[:, iu0]
    W2_k = W2[:, iu1]
    v2_diag = (W2**2) @ var_h_marg
    v2_off = 2 * np.sum(W2_i * W2_k * Cov_h_off[None, :], axis=1)
    v2_pred = v2_diag + v2_off
    return v2_pred

# Function of beta
def v2_pred_from_beta(beta):
    rho = base_rho + delta_rho.T @ beta
    return v2_pred_from_rho(rho)

# Compute base v2_pred
beta0 = np.zeros(num_beta)
v2_0 = v2_pred_from_beta(beta0)
residual0 = v2_0 - v2
print("Initial residual norm:", np.linalg.norm(residual0))

# Compute Jacobian via finite differences
eps = 1e-6
J = np.zeros((q, num_beta))
for k in range(num_beta):
    beta_pert = beta0.copy()
    beta_pert[k] = eps
    v2_pert = v2_pred_from_beta(beta_pert)
    J[:, k] = (v2_pert - v2_0) / eps
    if k % 10 == 0:
        print(f"Computed column {k+1}/{num_beta}")

# Solve for beta step
delta_v2 = -residual0
# Regularized least squares
beta_step = np.linalg.lstsq(J, delta_v2, rcond=None)[0]
print("Beta step norm:", np.linalg.norm(beta_step))

# Evaluate new residual
beta1 = beta0 + beta_step
v2_1 = v2_pred_from_beta(beta1)
residual1 = v2_1 - v2
print("Residual norm after step:", np.linalg.norm(residual1))
print("Max residual after step:", np.max(np.abs(residual1)))

# Save beta1 for later
np.savez('/work/beta1.npz', beta=beta1)
print("Saved beta1")
