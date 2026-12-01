# WHY: Sample t vectors that keep v2_pred close to v2, and compute the error of our fixed U,V under the corresponding Cov_h, to estimate robustness.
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
N = null_space(A_mat)

# R0 and R_k basis
std1 = np.sqrt(v1)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

R_k_array = np.zeros((N.shape[1], n_h, n_h))
for k in range(N.shape[1]):
    N_mat = vec_to_sym(N[:, k])
    C1_k = W1 @ N_mat @ W1.T
    R_k_array[k] = C1_k / np.outer(std1, std1)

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

def compute_Cov_h(R):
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

def compute_v2_pred_from_t(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    Cov_h = compute_Cov_h(R)
    return np.diag(W2 @ Cov_h @ W2.T)

# Load our fixed U,V
cand = np.load('/work/answer_opt.npz')
U_opt = cand['U']
V_opt = cand['V']
E_mat = U_opt @ V_opt - W2
Dsqrt = g2 / np.sqrt(v2)

def compute_error_from_t(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    Cov_h = compute_Cov_h(R)
    L = sqrtm(Cov_h)
    L = np.real(L)
    temp = Dsqrt[:, None] * (E_mat @ L)
    err = np.sum(temp**2)
    return err

def min_eig_Sigma(t):
    S = S0 + N @ t
    Sigma = vec_to_sym(S)
    eigvals = np.linalg.eigvalsh(Sigma)
    return eigvals.min()

# Sample random t around the optimal t (which we don't have, but we can start from t=0 and do random steps)
np.random.seed(42)
n_trials = 2000
accepted = 0
max_mse = 1e-5  # threshold for v2 mismatch
errors = []
v2_mses = []
for i in range(n_trials):
    # sample t from a Gaussian with small variance
    t = np.random.randn(N.shape[1]) * 0.05
    me = min_eig_Sigma(t)
    if me <= 1e-8:
        continue
    v2_pred = compute_v2_pred_from_t(t)
    mse = np.mean((v2_pred - v2)**2)
    if mse < max_mse:
        err = compute_error_from_t(t)
        errors.append(err)
        v2_mses.append(mse)
        accepted += 1
        if accepted <= 10:
            print(f"Accepted {accepted}: mse={mse:.6g}, error={err:.6f}, rel_err={err/np.sum(g2**2):.6f}")
        if accepted % 100 == 0:
            print(f"Accepted {accepted} so far...")

print(f"\nTotal accepted: {accepted}")
if errors:
    errors = np.array(errors)
    total_var = np.sum(g2**2)
    rel_errors = errors / total_var
    print("Relative error stats: min={:.6f}, max={:.6f}, mean={:.6f}, std={:.6f}".format(
        rel_errors.min(), rel_errors.max(), rel_errors.mean(), rel_errors.std()))
