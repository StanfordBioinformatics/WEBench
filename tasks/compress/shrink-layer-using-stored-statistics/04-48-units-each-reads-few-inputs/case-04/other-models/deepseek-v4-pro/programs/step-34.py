# WHY: Implement a function to compute v2_pred from beta and time it.
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

# Load precomputed data
data = np.load('/work/precomp.npz')
W1 = data['W1']
W2 = data['W2']
v1 = data['v1']
v2 = data['v2']
g1 = data['g1']
be1 = data['be1']
Sigma0 = data['Sigma0']
N_mat = data['N_mat']
C0 = data['C0']
Ck_list = data['Ck_list']
Sgn = data['Sgn']
iu = data['iu']
iu0 = iu[0]
iu1 = iu[1]
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
mu_h_marg = data['mu_h_marg']
var_h_marg = data['var_h_marg']

p = 48
num_beta = N_mat.shape[0]

# Function to compute Cov_h and v2_pred given beta
def compute_v2_pred(beta):
    # beta: (num_beta,) array
    # Compute Sigma
    Sigma = Sigma0.copy()
    for k in range(num_beta):
        Sigma += beta[k] * N_mat[k]
    
    # Compute correlation of z1
    C = W1 @ Sigma @ W1.T
    R = C / np.sqrt(v1[:, None] * v1[None, :])  # correlation
    
    # Compute rho for each pair
    R_off = R[iu0, iu1]
    rho_off = Sgn[iu0, iu1] * R_off
    
    # Clip rho to valid range
    rho_clipped = np.clip(rho_off, -1.0 + 1e-12, 1.0 - 1e-12)
    
    # Compute G for each pair
    delta = np.sqrt(1 - rho_clipped**2)
    phi_a = norm.pdf(a_i)
    phi_b = norm.pdf(a_k)
    Phi_a_rb = norm.cdf((a_i - rho_clipped * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_clipped * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_clipped * a_k) / delta)
    
    M00 = np.empty_like(rho_clipped)
    for idx in range(len(rho_clipped)):
        cov = [[1, rho_clipped[idx]], [rho_clipped[idx], 1]]
        # Use allow_singular=True to handle near-perfect correlations
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    
    M10 = phi_a * Phi_b_ra + rho_clipped * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_clipped * phi_a * Phi_b_ra
    M11 = rho_clipped * M00 - rho_clipped * a_k * phi_b * Phi_a_rb - rho_clipped * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G_off = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    
    Cov_h_off = sigma_i * sigma_k * (G_off - mu_i_marg * mu_k_marg)
    
    Cov_h = np.diag(var_h_marg)
    Cov_h[iu0, iu1] = Cov_h_off
    Cov_h[iu1, iu0] = Cov_h_off
    
    v2_pred = np.sum((W2 @ Cov_h) * W2, axis=1)
    return v2_pred, Cov_h

# Test with beta = 0
t0 = time.time()
v2_pred, Cov_h = compute_v2_pred(np.zeros(num_beta))
t1 = time.time()
print("Time for one evaluation:", t1 - t0)
print("v2_pred vs v2 max diff:", np.max(np.abs(v2_pred - v2)))
print("Sum squared diff:", np.sum((v2_pred - v2)**2))
