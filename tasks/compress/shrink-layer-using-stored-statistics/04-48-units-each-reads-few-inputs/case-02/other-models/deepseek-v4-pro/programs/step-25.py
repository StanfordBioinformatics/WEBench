# WHY: Precompute all needed arrays for the optimization and test the gradient computation.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

n_h = 48
n_out = 96

# Precompute constants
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

# Particular Sigma and nullspace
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

# Precompute R0 and R_k basis
std1 = np.sqrt(v1)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

print("Computing R_k_array...")
t0 = time.time()
R_k_list = []
for k in range(N.shape[1]):
    N_mat = vec_to_sym(N[:, k])
    C1_k = W1 @ N_mat @ W1.T
    R_k = C1_k / np.outer(std1, std1)
    R_k_list.append(R_k)
R_k_array = np.array(R_k_list)  # (56, 48, 48)
t1 = time.time()
print("Done, time:", t1 - t0)
print("R_k_array shape:", R_k_array.shape)

# Precompute W2 product terms for gradient: we need W2_i,p W2_i,q summed with res_i.
# We'll compute on the fly.

# Functions for bivariate moments
def Phi2_cdf(alpha, beta, rho):
    """P(U <= alpha, V <= beta) for standard bivariate normal with corr rho."""
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
    return multivariate_normal(mean=[0.,0.], cov=[[1., rho], [rho, 1.]]).cdf([alpha, beta])

def E_relu_relu(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        # use near 1 approximation to avoid degenerate case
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

# Test a few values to ensure no NaN
for p, q in [(0,0), (0,1), (1,0)]:
    rho = R0[p, q]
    val = E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
    print(f"p={p}, q={q}, rho={rho:.6f}, E={val:.6f}")

# Function to compute v2_pred, Cov_h, Phi2_mat, and optionally gradient components
def compute_all(R):
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    Phi2_mat = np.zeros((n_h, n_h))
    # Clip R
    Rc = np.clip(R, -1+1e-12, 1-1e-12)
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        Phi2_mat[p, p] = norm.cdf(alpha_vec[p])
        for q in range(p+1, n_h):
            rho = Rc[p, q]
            L = Phi2_cdf(alpha_vec[p], alpha_vec[q], rho)
            E_hh = aa[p, q] * E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
            Phi2_mat[p, q] = L
            Phi2_mat[q, p] = L
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred, Cov_h, Phi2_mat

# Test speed
t0 = time.time()
v2_pred0, Cov_h0, Phi2_0 = compute_all(R0)
t1 = time.time()
print("\nTime for compute_all:", t1 - t0)
print("MSE v2_pred0:", np.mean((v2_pred0 - v2)**2))

# Gradient check
def fun(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    v2_pred, _, _ = compute_all(R)
    return 0.5 * np.sum((v2_pred - v2)**2)

def grad(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    v2_pred, Cov_h, Phi2_mat = compute_all(R)
    res = v2_pred - v2  # 96
    # M = W2^T @ diag(res) @ W2
    res_diag = np.diag(res)
    M = W2.T @ res_diag @ W2  # (48,48)
    # P = aa * Phi2_mat * M
    P = aa * Phi2_mat * M  # elementwise product
    # Gradient: sum over p,q P[p,q] * R_k[p,q]
    # We can compute G_k = np.sum(P * R_k_array[k], axis=(0,1))
    # Vectorized: G = np.tensordot(R_k_array, P, axes=([1,2],[0,1]))
    G = np.tensordot(R_k_array, P, axes=([1,2],[0,1]))  # (56,)
    return G

# Finite difference check
t0_vec = np.zeros(N.shape[1])
f0 = fun(t0_vec)
print("f0:", f0)
g0 = grad(t0_vec)
print("Gradient norm:", np.linalg.norm(g0))

eps = 1e-5
g_fd = np.zeros(5)
for k in range(5):
    t_plus = t0_vec.copy()
    t_plus[k] += eps
    f_plus = fun(t_plus)
    t_minus = t0_vec.copy()
    t_minus[k] -= eps
    f_minus = fun(t_minus)
    g_fd[k] = (f_plus - f_minus) / (2 * eps)
print("Analytic grad[:5]:", g0[:5])
print("FD grad[:5]:", g_fd)
print("Relative diff:", np.abs(g0[:5] - g_fd) / (1e-8 + np.abs(g_fd)))
