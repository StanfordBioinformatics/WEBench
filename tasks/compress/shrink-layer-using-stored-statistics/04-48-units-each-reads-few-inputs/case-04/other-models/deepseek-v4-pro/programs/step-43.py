# WHY: Perform a few Gauss-Newton iterations to find beta that matches v2.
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

def v2_pred_from_beta(beta):
    rho = base_rho + delta_rho.T @ beta
    return v2_pred_from_rho(rho)

def compute_jacobian(beta, eps=1e-6):
    v2_base = v2_pred_from_beta(beta)
    J = np.zeros((q, num_beta))
    for k in range(num_beta):
        beta_pert = beta.copy()
        beta_pert[k] += eps
        v2_pert = v2_pred_from_beta(beta_pert)
        J[:, k] = (v2_pert - v2_base) / eps
    return J, v2_base

beta = np.zeros(num_beta)
for it in range(6):
    t0 = time.time()
    J, v2_curr = compute_jacobian(beta)
    residual = v2_curr - v2
    res_norm = np.linalg.norm(residual)
    print(f"Iteration {it}: residual norm = {res_norm:.6f}, max abs = {np.max(np.abs(residual)):.6f}")
    if res_norm < 1e-6:
        break
    # Solve J step = -residual
    step = np.linalg.lstsq(J, -residual, rcond=None)[0]
    # Damping
    beta_new = beta + step
    # Evaluate new residual
    v2_new = v2_pred_from_beta(beta_new)
    res_new = v2_new - v2
    res_new_norm = np.linalg.norm(res_new)
    if res_new_norm < res_norm:
        beta = beta_new
        print(f"  Accepted step, new residual norm = {res_new_norm:.6f}")
    else:
        # Line search
        for alpha in [0.5, 0.25, 0.1]:
            beta_try = beta + alpha * step
            v2_try = v2_pred_from_beta(beta_try)
            res_try = v2_try - v2
            res_try_norm = np.linalg.norm(res_try)
            if res_try_norm < res_norm:
                beta = beta_try
                print(f"  Accepted step with alpha={alpha}, new residual norm = {res_try_norm:.6f}")
                break
        else:
            print("  Line search failed, stopping.")
            break
    t1 = time.time()
    print(f"  Time for iteration: {t1 - t0:.2f}s")

# Save final beta
np.savez('/work/beta_opt.npz', beta=beta)
print("Final beta saved.")
