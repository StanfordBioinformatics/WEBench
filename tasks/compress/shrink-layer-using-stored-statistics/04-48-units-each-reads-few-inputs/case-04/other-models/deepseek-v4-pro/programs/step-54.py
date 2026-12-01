# WHY: Parameterize Sigma = L L^T with L lower triangular, unconstrained. Compute v1_pred and v2_pred and minimize mismatch to given v1, v2.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize
from scipy.linalg import sqrtm
import time

# Load W1, W2, etc.
W1 = np.load('/work/precomp.npz')['W1']
W2 = np.load('/work/opt_data.npz')['W2']
v1 = np.load('/work/precomp.npz')['v1']
v2 = np.load('/work/opt_data.npz')['v2']
g1 = np.load('/work/precomp.npz')['g1']
be1 = np.load('/work/precomp.npz')['be1']
g2 = np.load('/work/precomp.npz')['g2']

n = 12
p = 48
q = 96

# Precompute marginal moments
sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Function to compute v2_pred from L (lower triangular 12x12)
def v2_pred_from_L(L_flat):
    # L_flat: 78 parameters: first 12 diagonal (will be exponentiated), then off-diagonals row by row
    L = np.zeros((n, n))
    idx = 0
    for i in range(n):
        L[i, i] = np.exp(L_flat[idx])  # ensure positive
        idx += 1
        for j in range(i+1, n):
            L[i, j] = L_flat[idx]
            idx += 1
    Sigma = L @ L.T
    # Compute v1_pred
    v1_pred = np.sum((W1 @ Sigma) * W1, axis=1)
    # Compute correlation of z1
    C = W1 @ Sigma @ W1.T
    R = C / np.sqrt(v1_pred[:, None] * v1_pred[None, :])
    # Clip R to valid range
    R_clip = np.clip(R, -1.0 + 1e-12, 1.0 - 1e-12)
    # Compute rho for each pair
    iu0 = np.load('/work/opt_data.npz')['iu0']
    iu1 = np.load('/work/opt_data.npz')['iu1']
    R_off = R_clip[iu0, iu1]
    Sgn = np.sign(g1[:, None] * g1[None, :])
    rho_off = Sgn[iu0, iu1] * R_off
    # Compute G
    a_i = np.load('/work/opt_data.npz')['a_i']
    a_k = np.load('/work/opt_data.npz')['a_k']
    sigma_i = np.load('/work/opt_data.npz')['sigma_i']
    sigma_k = np.load('/work/opt_data.npz')['sigma_k']
    mu_i_marg = np.load('/work/opt_data.npz')['mu_i_marg']
    mu_k_marg = np.load('/work/opt_data.npz')['mu_k_marg']
    phi_a = norm.pdf(a_i)
    phi_b = norm.pdf(a_k)
    mu_prod = mu_i_marg * mu_k_marg
    sigma_prod = sigma_i * sigma_k
    delta = np.sqrt(1 - rho_off**2)
    Phi_a_rb = norm.cdf((a_i - rho_off * a_k) / delta)
    Phi_b_ra = norm.cdf((a_k - rho_off * a_i) / delta)
    phi_a_rb = norm.pdf((a_i - rho_off * a_k) / delta)
    M00 = np.empty(len(rho_off))
    for idx in range(len(rho_off)):
        cov = [[1, rho_off[idx]], [rho_off[idx], 1]]
        M00[idx] = multivariate_normal.cdf([a_i[idx], a_k[idx]], mean=[0,0], cov=cov, allow_singular=True)
    M10 = phi_a * Phi_b_ra + rho_off * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho_off * phi_a * Phi_b_ra
    M11 = rho_off * M00 - rho_off * a_k * phi_b * Phi_a_rb - rho_off * a_i * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    G = M11 + a_k * M10 + a_i * M01 + a_i * a_k * M00
    Cov_h_off = sigma_prod * (G - mu_prod)
    # v2_pred
    W2_i = W2[:, iu0]
    W2_k = W2[:, iu1]
    v2_diag = (W2**2) @ var_h_marg
    v2_off = 2 * np.sum(sigma_prod[None, :] * W2_i * W2_k * (G - mu_prod), axis=1)
    v2_pred = v2_diag + v2_off
    return v1_pred, v2_pred

# Test initial L: identity matrix yields Sigma = I.
# We'll initialize L to something that gives reasonable v1_pred close to v1? Actually, we can initialize L from the Cholesky of a guess. Let's use the particular solution Sigma0, but it's not PD. We can use the nearest PD matrix to Sigma0.
precomp = np.load('/work/precomp.npz')
Sigma0 = precomp['Sigma0']
# Find nearest PD
w, V = np.linalg.eigh(Sigma0)
w_pos = np.maximum(w, 1e-6)
Sigma0_pd = V @ np.diag(w_pos) @ V.T
L0 = np.linalg.cholesky(Sigma0_pd)
# Flatten L0
L0_flat = []
for i in range(n):
    L0_flat.append(np.log(L0[i,i]))
    for j in range(i+1, n):
        L0_flat.append(L0[i,j])
L0_flat = np.array(L0_flat)

v1_pred0, v2_pred0 = v2_pred_from_L(L0_flat)
print("Initial v1 residual norm:", np.linalg.norm(v1_pred0 - v1))
print("Initial v2 residual norm:", np.linalg.norm(v2_pred0 - v2))

# Objective: weighted sum of squared errors
def objective(L_flat):
    v1p, v2p = v2_pred_from_L(L_flat)
    loss = np.sum((v1p - v1)**2) / len(v1) + np.sum((v2p - v2)**2) / len(v2)
    return loss

# Test gradient? We'll use finite differences (slow but doable).
# This optimization has 78 parameters, each function eval takes ~0.22s. 78*0.22 = 17s per gradient evaluation. That's too slow for many iterations. We can try to use the fact that we only need to match v2, and v1 is automatically matched if we use the nullspace parameterization but enforce PD. But maybe we can just do a few iterations of gradient descent.

# Let's try to use scipy.optimize.minimize with L-BFGS-B and see if it improves.
print("Starting optimization...")
t0 = time.time()
res = minimize(objective, L0_flat, method='L-BFGS-B', options={'maxiter': 50, 'disp': True})
t1 = time.time()
print("Time:", t1 - t0)
print("Final loss:", res.fun)
v1p, v2p = v2_pred_from_L(res.x)
print("v1 residual norm:", np.linalg.norm(v1p - v1))
print("v2 residual norm:", np.linalg.norm(v2p - v2))
