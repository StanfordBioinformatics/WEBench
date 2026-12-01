# WHY: Check positive definiteness of Sigma for t_opt and improve optimization.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space, sqrtm
from scipy.optimize import minimize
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
Phi_diag = norm.cdf(alpha_vec)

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

# R0 and R_k basis
std1 = np.sqrt(v1)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

print("Computing R_k_array...")
t0 = time.time()
R_k_array = np.zeros((N.shape[1], n_h, n_h))
for k in range(N.shape[1]):
    N_mat = vec_to_sym(N[:, k])
    C1_k = W1 @ N_mat @ W1.T
    R_k_array[k] = C1_k / np.outer(std1, std1)
t1 = time.time()
print("Done, time:", t1 - t0)

# Robust bivariate CDF
def Phi2_cdf(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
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

def compute_all(R):
    Cov_h = np.zeros((n_h, n_h))
    Phi2_mat = np.zeros((n_h, n_h))
    Rc = np.clip(R, -1+1e-12, 1-1e-12)
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        Phi2_mat[p, p] = Phi_diag[p]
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

# Load previous t_opt if any, else start from zero.
# We'll start from zero and run more iterations.
t0_vec = np.zeros(N.shape[1])

def fun(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    v2_pred, _, _ = compute_all(R)
    return 0.5 * np.sum((v2_pred - v2)**2)

def grad(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    v2_pred, _, Phi2_mat = compute_all(R)
    res = v2_pred - v2
    temp = W2 * res[:, np.newaxis]
    M = temp.T @ W2
    P = aa * Phi2_mat * M
    G = np.tensordot(R_k_array, P, axes=([1,2],[0,1]))
    return G

# Run L-BFGS-B with more iterations
options = {'maxiter': 500, 'gtol': 1e-14, 'ftol': 1e-14}
print("Starting optimization...")
res = minimize(fun, t0_vec, method='L-BFGS-B', jac=grad, options=options)
print(res.message)
print("Iterations:", res.nit)
print("Final f:", res.fun)
t_opt = res.x

# Compute v2 match
v2_pred_opt, Cov_h_opt, Phi2_opt = compute_all(R0 + np.tensordot(t_opt, R_k_array, axes=1))
print("Final max diff v2:", np.abs(v2_pred_opt - v2).max())
print("Final MSE v2:", np.mean((v2_pred_opt - v2)**2))

# Check Sigma positive definiteness
S_opt = S0 + N @ t_opt
Sigma_opt = vec_to_sym(S_opt)
eigvals = np.linalg.eigvalsh(Sigma_opt)
print("Sigma_opt min eig:", eigvals.min())
print("Sigma_opt max eig:", eigvals.max())

# Compute optimal U,V under Cov_h_opt
L = sqrtm(Cov_h_opt)
L = np.real(L)
Dsqrt = g2 / np.sqrt(v2)
K = Dsqrt[:, None] * (W2 @ L)
U_K, s_K, Vt_K = np.linalg.svd(K, full_matrices=False)
total_var_y = np.sum(g2**2)
rest_sq = np.sum(s_K[12:]**2)
relative_error = rest_sq / total_var_y
print("Expected relative error under Cov_h_opt:", relative_error)

# Build U, V, b
M = U_K[:, :12] @ np.diag(s_K[:12])
U_opt = M / Dsqrt[:, None]
V_opt = Vt_K[:12, :] @ np.linalg.inv(L)
b_opt = b2 + (W2 - U_opt @ V_opt) @ Eh_marg

# Check shapes and max abs
print("U_opt shape:", U_opt.shape)
print("V_opt shape:", V_opt.shape)
print("Max abs entries U:", np.max(np.abs(U_opt)))
print("Max abs entries V:", np.max(np.abs(V_opt)))
print("Max abs entries b:", np.max(np.abs(b_opt)))

# Save
np.savez('/work/answer_opt.npz', U=U_opt, V=V_opt, b=b_opt)
print("Saved.")
