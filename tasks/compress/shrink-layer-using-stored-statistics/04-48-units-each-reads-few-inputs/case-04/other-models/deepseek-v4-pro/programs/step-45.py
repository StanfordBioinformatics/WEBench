# WHY: Compute the singular values of the Jacobian at beta=0 to check conditioning.
import numpy as np

# Load the Jacobian we computed earlier? We didn't save it. Let's recompute a few columns and check rank.
# Actually, we can compute the full Jacobian again and look at SVD.
from scipy.stats import norm, multivariate_normal
import time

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
    return v2_diag + v2_off

def v2_pred_from_beta(beta):
    rho = base_rho + delta_rho.T @ beta
    return v2_pred_from_rho(rho)

beta0 = np.zeros(num_beta)
v2_0 = v2_pred_from_beta(beta0)
J = np.zeros((q, num_beta))
eps = 1e-6
for k in range(num_beta):
    beta_pert = beta0.copy()
    beta_pert[k] = eps
    v2_pert = v2_pred_from_beta(beta_pert)
    J[:, k] = (v2_pert - v2_0) / eps
    if k % 10 == 0:
        print(f"Column {k}")

# SVD of J
U_j, s_j, Vt_j = np.linalg.svd(J, full_matrices=False)
print("Singular values of J:")
print(s_j)
print("Condition number:", s_j[0] / s_j[-1])
