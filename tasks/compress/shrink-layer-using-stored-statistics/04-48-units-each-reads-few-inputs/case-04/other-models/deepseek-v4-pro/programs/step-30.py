# WHY: Fix indexing and compute v2_pred at beta=0.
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
g2 = data['g2']

p = 48
q = 96

sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Load precomputed pair data
iu = data['iu']  # shape (2, 1128)
iu0 = iu[0]
iu1 = iu[1]
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
C0_off = data['C0_off']
Sgn = data['Sgn']
Sgn_off = Sgn[iu0, iu1]  # shape (1128,)

# Compute R0_off
v1_i = v1[iu0]
v1_k = v1[iu1]
R0_off = C0_off / np.sqrt(v1_i * v1_k)

# Function to compute G for a vector of rho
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

rho_off = Sgn_off * R0_off
t0 = time.time()
G_off = G_vec(a_i, a_k, rho_off)
t1 = time.time()
print("Time to compute G for 1128 pairs:", t1 - t0)

Cov_h_off = sigma_i * sigma_k * (G_off - mu_i_marg * mu_k_marg)

Cov_h = np.diag(var_h_marg)
Cov_h[iu0, iu1] = Cov_h_off
Cov_h[iu1, iu0] = Cov_h_off

v2_pred = np.sum((W2 @ Cov_h) * W2, axis=1)

diff = v2_pred - v2
rel_diff = diff / v2
print("Max absolute diff:", np.max(np.abs(diff)))
print("Max relative diff:", np.max(np.abs(rel_diff)))
print("Sum of squared diffs:", np.sum(diff**2))
print("v2 range: min", np.min(v2), "max", np.max(v2))
# Also compute the gradient-like info for optimization later
