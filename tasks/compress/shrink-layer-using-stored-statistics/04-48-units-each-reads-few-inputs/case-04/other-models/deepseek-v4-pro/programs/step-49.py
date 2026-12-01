# WHY: Use scipy.optimize.least_squares with analytic Jacobian to match v2, and track tail sum.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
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

phi_a = norm.pdf(a_i)
phi_b = norm.pdf(a_k)
mu_prod = mu_i_marg * mu_k_marg
sigma_prod = sigma_i * sigma_k
W2_i = W2[:, iu0]
W2_k = W2[:, iu1]
coeff = sigma_prod[None, :] * W2_i * W2_k  # (96, 1128)
g2 = np.load('/work/precomp.npz')['g2']
Dsqrt = np.sqrt((g2**2) / v2)

# Precompute v2_diag
v2_diag = (W2**2) @ var_h_marg

def fun_and_jac(beta):
    rho = base_rho + delta_rho.T @ beta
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
    v2_off = 2 * np.sum(coeff * (G - mu_prod), axis=1)
    v2_pred = v2_diag + v2_off
    residual = v2_pred - v2
    # Jacobian
    weighted_coeff = coeff * M00[None, :]
    J = 2.0 * weighted_coeff @ delta_rho.T
    return residual, J

def compute_tail(beta):
    rho = base_rho + delta_rho.T @ beta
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
    Cov_h = np.diag(var_h_marg)
    Cov_h[iu0, iu1] = Cov_h_off
    Cov_h[iu1, iu0] = Cov_h_off
    w, V = np.linalg.eigh(Cov_h)
    if np.min(w) < -1e-8:
        w = np.maximum(w, 0)
        Cov_h = V @ np.diag(w) @ V.T
    try:
        L = np.linalg.cholesky(Cov_h)
    except:
        L = sqrtm(Cov_h).real
    M = Dsqrt[:, None] * (W2 @ L)
    _, S, _ = np.linalg.svd(M, full_matrices=False)
    tail = np.sum(S[12:]**2)
    return tail

# Initial beta from previous best
beta_data = np.load('/work/beta_best.npz')
beta0 = beta_data['beta']
print("Initial tail:", compute_tail(beta0))

# Use least_squares with trf method
# Wrap to return only residual, but we need to provide Jacobian
def residual_fun(beta):
    res, _ = fun_and_jac(beta)
    return res

def jac_fun(beta):
    _, J = fun_and_jac(beta)
    return J

# Track best tail
best_beta = beta0.copy()
best_tail = compute_tail(beta0)
best_res_norm = np.linalg.norm(residual_fun(beta0))

def callback(beta, res):
    global best_beta, best_tail, best_res_norm
    tail = compute_tail(beta)
    res_norm = np.linalg.norm(res)
    if tail < best_tail:
        best_tail = tail
        best_beta = beta.copy()
        best_res_norm = res_norm
    print(f"  res_norm={res_norm:.6f}, tail={tail:.6f}, best_tail={best_tail:.6f}")

print("Starting optimization...")
t0 = time.time()
res = least_squares(residual_fun, beta0, jac=jac_fun, method='trf', 
                    max_nfev=200, xtol=1e-12, ftol=1e-12, gtol=1e-12,
                    verbose=2, callback=callback)
t1 = time.time()
print(f"Optimization finished in {t1-t0:.2f}s")
print("Final residual norm:", np.linalg.norm(res.fun))
print("Final tail:", compute_tail(res.x))
print("Best tail:", best_tail)
# Save best beta
np.savez('/work/beta_best2.npz', beta=best_beta)
print("Best beta saved.")
