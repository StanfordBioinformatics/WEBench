# WHY: Compute v2_pred for Sigma0 and evaluate error. Also set up the nullspace parameterization.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# mu
mu, _, _, _ = np.linalg.lstsq(W1, m1 - b1, rcond=None)

# Particular Sigma from v1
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
print("Sigma0 min eig:", np.linalg.eigvalsh(Sigma0).min())

# Nullspace
N = null_space(A)  # 78 x 56
print("N shape:", N.shape)

# Functions for moments
def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

def E_relu_relu(alpha, beta, rho):
    if abs(rho) > 1 - 1e-12:
        rho = np.sign(rho) * (1 - 1e-12)
    s = np.sqrt(1 - rho**2)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([alpha, beta])
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    Phi_b_given_a = norm.cdf((beta - rho * alpha) / s)
    Phi_a_given_b = norm.cdf((alpha - rho * beta) / s)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_a_given_b
    term3 = beta * phi_a * Phi_b_given_a
    term4 = s * phi_b * norm.pdf((alpha - rho * beta) / s)
    E = term1 + term2 + term3 + term4
    return E

a = g1
alpha_vec = be1 / g1
Eh_marg = a * E_relu(alpha_vec)
Varh_analytic = a**2 * Var_relu(alpha_vec)

def compute_v2_pred(t):
    S = S0 + N @ t
    Sigma = vec_to_sym(S)
    C1 = W1 @ Sigma @ W1.T
    std1 = np.sqrt(np.diag(C1))
    # check diag matches v1
    # print("max err diag C1:", np.abs(np.diag(C1) - v1).max())
    R = C1 / np.outer(std1, std1)
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    for p in range(n_h):
        for q in range(p, n_h):
            rho = R[p, q]
            E_hh = a[p] * a[q] * E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
            if p == q:
                Cov_h[p, p] = E_hh - Eh_marg[p]**2
            else:
                Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
                Cov_h[q, p] = Cov_h[p, q]
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred

# Test t=0
t0 = time.time()
v2_pred0 = compute_v2_pred(np.zeros(N.shape[1]))
t1 = time.time()
print("Time for compute_v2_pred:", t1 - t0)
print("Max absolute diff v2_pred0 vs v2:", np.abs(v2_pred0 - v2).max())
print("Mean absolute diff:", np.mean(np.abs(v2_pred0 - v2)))
print("Max relative diff:", np.max(np.abs(v2_pred0 - v2) / v2))
print("Mean relative diff:", np.mean(np.abs(v2_pred0 - v2) / v2))
