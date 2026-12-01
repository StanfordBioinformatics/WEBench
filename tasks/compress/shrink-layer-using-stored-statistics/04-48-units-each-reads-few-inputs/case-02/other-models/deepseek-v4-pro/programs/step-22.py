# WHY: Set up the optimization to find Sigma by matching v2. Precompute constants and test gradient computation.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space
from scipy.optimize import minimize
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# Precompute constants
a = g1  # scaling for h
alpha = be1 / g1  # threshold for standard normal

# Marginal moments
def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

Eh_marg = a * E_relu(alpha)
Varh_marg = a**2 * Var_relu(alpha)
sigma_h = np.sqrt(Varh_marg)  # marginal std of h

# Standard deviations of z1 (fixed by v1)
std1 = np.sqrt(v1)

# Particular solution Sigma0 and nullspace
idx = np.triu_indices(12)
A = np.zeros((48, 78))
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A[i, k] = W1[i, p] * W1[i, q]
        else:
            A[i, k] = 2 * W1[i, p] * W1[i, q]
S0, _, _, _ = np.linalg.lstsq(A, v1, rcond=None)

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

Sigma0 = vec_to_sym(S0)
N = null_space(A)  # 78 x 56
print("Nullspace dimension:", N.shape[1])

# Precompute R0 and R_k (correlation matrix coefficients)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)

# For each nullspace basis vector, compute the corresponding symmetric matrix N_k (12x12) and then C1_k = W1 @ N_k @ W1.T
# N_k is a vector of length 78; we reshape to symmetric matrix.
R_k_list = []
print("Computing R_k basis...")
t0 = time.time()
for k in range(N.shape[1]):
    n_vec = N[:, k]
    N_mat = vec_to_sym(n_vec)
    C1_k = W1 @ N_mat @ W1.T
    R_k = C1_k / np.outer(std1, std1)
    R_k_list.append(R_k)
R_k_array = np.array(R_k_list)  # shape (56, 48, 48)
t1 = time.time()
print("Time:", t1 - t0)
print("R_k_array shape:", R_k_array.shape)

# Precompute product a_p * a_q
aa = np.outer(a, a)

# Precompute W2 product terms for gradient
# We need W2_i,p W2_i,q for each output i. We can compute a tensor but let's do efficiently later.

# Test function to compute v2_pred from R matrix
def compute_v2_pred_from_R(R):
    # R is 48x48 correlation matrix
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    # Clip R to avoid numerical issues
    R_clip = np.clip(R, -1+1e-12, 1-1e-12)
    # Compute Cov_h off-diagonals
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        for q in range(p+1, n_h):
            rho = R_clip[p, q]
            # E_relu_relu
            L = multivariate_normal.cdf([alpha[p], alpha[q]], mean=[0.,0.], cov=[[1., rho], [rho, 1.]])
            phi_a = norm.pdf(alpha[p])
            phi_b = norm.pdf(alpha[q])
            s = np.sqrt(1 - rho**2)
            A_val = (alpha[q] - rho * alpha[p]) / s
            B_val = (alpha[p] - rho * alpha[q]) / s
            Phi_A = norm.cdf(A_val)
            Phi_B = norm.cdf(B_val)
            term1 = L * (rho + alpha[p] * alpha[q])
            term2 = alpha[p] * phi_b * Phi_B
            term3 = alpha[q] * phi_a * Phi_A
            term4 = s * phi_b * norm.pdf(B_val)
            E_hh = aa[p, q] * (term1 + term2 + term3 + term4)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred

# Test with R0
print("Testing v2_pred from R0...")
v2_pred0 = compute_v2_pred_from_R(R0)
print("Max diff v2_pred0 vs v2:", np.abs(v2_pred0 - v2).max())
print("MSE:", np.mean((v2_pred0 - v2)**2))

# Define objective function for t
def fun(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)  # t shape (56,), R_k_array (56,48,48)
    v2_pred = compute_v2_pred_from_R(R)
    return 0.5 * np.sum((v2_pred - v2)**2)

def grad(t):
    # compute gradient analytically
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    R_clip = np.clip(R, -1+1e-12, 1-1e-12)
    n_h = 48
    # Compute Phi2 matrix for all pairs (including diagonal? diagonal rho=1)
    Phi2_mat = np.zeros((n_h, n_h))
    # Also need Cov_h to compute residual? Actually we need v2_pred and residual.
    Cov_h = np.zeros((n_h, n_h))
    # We can compute both in one loop
    res = np.zeros(96)
    # Precompute v2_pred? We'll compute in the loop.
    v2_pred = np.zeros(96)
    # For efficiency, compute Cov_h and Phi2_mat simultaneously
    for p in range(n_h):
        # diagonal
        rho = 1.0  # correlation of a variable with itself
        # For diagonal, Cov_h[p,p] = Varh_marg[p] (known)
        Cov_h[p, p] = Varh_marg[p]
        # Phi2 for diagonal is just Phi(alpha_p) (since U=V)
        # Actually Phi2(alpha, alpha; 1) = Phi(alpha)
        Phi2_mat[p, p] = norm.cdf(alpha[p])
        for q in range(p+1, n_h):
            rho = R_clip[p, q]
            L = multivariate_normal.cdf([alpha[p], alpha[q]], mean=[0.,0.], cov=[[1., rho], [rho, 1.]])
            phi_a = norm.pdf(alpha[p])
            phi_b = norm.pdf(alpha[q])
            s = np.sqrt(1 - rho**2)
            A_val = (alpha[q] - rho * alpha[p]) / s
            B_val = (alpha[p] - rho * alpha[q]) / s
            Phi_A = norm.cdf(A_val)
            Phi_B = norm.cdf(B_val)
            term1 = L * (rho + alpha[p] * alpha[q])
            term2 = alpha[p] * phi_b * Phi_B
            term3 = alpha[q] * phi_a * Phi_A
            term4 = s * phi_b * norm.pdf(B_val)
            E_hh = aa[p, q] * (term1 + term2 + term3 + term4)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
            # Phi2 for this pair
            Phi2_mat[p, q] = L
            Phi2_mat[q, p] = L
    # Now compute v2_pred
    # v2_pred_i = sum_{p,q} W2_{i,p} W2_{i,q} Cov_h_{p,q}
    # We can compute as: diag(W2 @ Cov_h @ W2.T)
    temp = W2 @ Cov_h
    v2_pred = np.sum(temp * W2, axis=1)  # since (W2 @ Cov_h) is (96,48), elementwise with W2 and sum over axis=1
    # Actually diag(W2 @ Cov_h @ W2.T) = sum_{q} (W2 @ Cov_h)_{i,q} * W2_{i,q} = sum_q (sum_p W2_{i,p} Cov_h_{p,q}) * W2_{i,q}
    # That's exactly what the above does.
    res = v2_pred - v2
    # Gradient: df/dt_k = sum_i res_i * dv2_pred_i/dt_k
    # dv2_pred_i/dt_k = sum_{p,q} W2_{i,p} W2_{i,q} aa_{p,q} Phi2_mat_{p,q} R_k_{p,q}
    # We can compute for each k: G_k = sum_i res_i * sum_{p,q} W2_i,p W2_i,q aa_pq Phi2_pq R_k_pq
    # = sum_{p,q} aa_pq Phi2_pq R_k_pq * (sum_i res_i W2_i,p W2_i,q)
    # Precompute M = W2^T @ diag(res) @ W2? Let's derive:
    # sum_i res_i W2_i,p W2_i,q = (W2^T diag(res) W2)_{p,q}
    res_diag = np.diag(res)
    M = W2.T @ res_diag @ W2  # (48,48)
    # Then G_k = sum_{p,q} aa_{p,q} Phi2_{p,q} R_k_{p,q} M_{p,q}
    # = sum_{p,q} (aa * Phi2_mat * M)_{p,q} * R_k_{p,q}
    # So we can compute elementwise product and then contract with R_k.
    # Actually, G_k = np.sum(aa * Phi2_mat * M * R_k_array[k])
    # We can compute the product matrix P = aa * Phi2_mat * M
    # Then G = np.sum(P[None,:,:] * R_k_array, axis=(1,2))
    P = aa * Phi2_mat * M
    G = np.sum(P * R_k_array, axis=(1,2))  # shape (56,)
    return G

# Test gradient at t=0
t0_vec = np.zeros(N.shape[1])
f0 = fun(t0_vec)
print("f0:", f0)
g0 = grad(t0_vec)
print("Gradient norm:", np.linalg.norm(g0))

# Finite difference check
eps = 1e-6
g_fd = np.zeros_like(g0)
for k in range(min(5, len(g0))):
    t_plus = t0_vec.copy()
    t_plus[k] += eps
    f_plus = fun(t_plus)
    t_minus = t0_vec.copy()
    t_minus[k] -= eps
    f_minus = fun(t_minus)
    g_fd[k] = (f_plus - f_minus) / (2 * eps)
print("Analytic grad[:5]:", g0[:5])
print("FD grad[:5]:", g_fd[:5])
