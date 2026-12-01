# WHY: Fix the Phi2_cdf with allow_singular=True and compute the optimal rank-12 error under Cov_h0.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space, sqrtm
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

n_h = 48
n_out = 96

# Constants
a = g1
alpha_vec = be1 / g1
aa = np.outer(a, a)

def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

Eh_marg = a * E_relu(alpha_vec)
Varh_marg = a**2 * Var_relu(alpha_vec)

# Particular Sigma
idx = np.triu_indices(12)
A_mat = np.zeros((48, 78))
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A_mat[i, k] = W1[i, p] * W1[i, q]
        else:
            A_mat[i, k] = 2 * W1[i, p] * W1[i, q]
S0, _, _, _ = np.linalg.lstsq(A_mat, v1, rcond=None)

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

Sigma0 = vec_to_sym(S0)
N = null_space(A_mat)  # 78 x 56
print("Nullspace dim:", N.shape[1])

# R0
std1 = np.sqrt(v1)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

# Bivariate CDF robust
def Phi2_cdf(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
    # Use allow_singular=True to handle near-singular covariance
    return multivariate_normal.cdf([alpha, beta], mean=[0.,0.], cov=[[1., rho], [rho, 1.]], allow_singular=True)

def E_relu_relu(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return E_relu_relu_generic(alpha, beta, 1 - 1e-12)
    if rho <= -1 + 1e-12:
        return E_relu_relu_generic(alpha, beta, -1 + 1e-12)
    return E_relu_relu_generic(alpha, beta, rho)

def E_relu_relu_generic(alpha, beta, rho):
    s = np.sqrt(1 - rho**2)
    L = Phi2_cdf(alpha, beta, rho)
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    A_val = (beta - rho * alpha) / s
    B_val = (alpha - rho * beta) / s
    Phi_A = norm.cdf(A_val)
    Phi_B = norm.cdf(B_val)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * norm.pdf(B_val)
    return term1 + term2 + term3 + term4

# Compute Cov_h0
def compute_Cov_h(R):
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    Rc = np.clip(R, -1+1e-12, 1-1e-12)
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        for q in range(p+1, n_h):
            rho = Rc[p, q]
            E_hh = aa[p, q] * E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
    return Cov_h

Cov_h0 = compute_Cov_h(R0)
print("Cov_h0 eigenvalues min:", np.linalg.eigvalsh(Cov_h0).min())

# Compute D = diag(g2^2 / v2)
D = g2**2 / v2
Dsqrt = np.sqrt(D)

# Compute A = Dsqrt @ W2 @ L, where L L^T = Cov_h0
# Use symmetric sqrt
L = sqrtm(Cov_h0)
print("L shape:", L.shape)
print("L is real?", np.allclose(L.imag, 0))
L = np.real(L)

A = Dsqrt[:, None] * (W2 @ L)  # broadcasting: Dsqrt (96,) * (W2 @ L) (96,48)
# Actually Dsqrt[:, None] * (W2 @ L) works
print("A shape:", A.shape)

# SVD
U_A, s_A, Vt_A = np.linalg.svd(A, full_matrices=False)
print("Top 12 singular values:", s_A[:12])
total_sq = np.sum(s_A**2)
top12_sq = np.sum(s_A[:12]**2)
rest_sq = np.sum(s_A[12:]**2)
print("Total weighted variance:", total_sq)
print("Top 12 sum sq:", top12_sq)
print("Rest sum sq (expected error):", rest_sq)
total_var_y = np.sum(g2**2)
print("Total var y:", total_var_y)
relative_error = rest_sq / total_var_y
print("Expected relative error under Cov_h0:", relative_error)
