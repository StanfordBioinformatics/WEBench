# WHY: Implement robust bivariate normal CDF and E_relu_relu, and test on R0.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# Precompute
a = g1
alpha_vec = be1 / g1
n_h = 48
n_out = 96

# Marginal moments
def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

Eh_marg = a * E_relu(alpha_vec)
Varh_marg = a**2 * Var_relu(alpha_vec)

# Bivariate normal CDF robust
def Phi2(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        # P(U <= alpha, -U <= beta) = P(-beta <= U <= alpha)
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([alpha, beta])

# E_relu_relu robust
def E_relu_relu(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        # U = V
        gamma = min(alpha, beta)
        delta = max(alpha, beta)
        L = norm.cdf(gamma)  # Phi2 = Phi(gamma)
        phi_g = norm.pdf(gamma)
        # E = L*(1 + alpha*beta) + phi_g*delta? Check formula for rho=1.
        # Actually from earlier we had: Phi(gamma)*(1 + gamma*delta) + phi(gamma)*delta
        # But careful: alpha, beta vs gamma, delta.
        # Let's re-derive: rho=1, U=V. E[max(0,U+alpha) max(0,U+beta)].
        # For U <= -delta (where delta = max(alpha,beta)), both are zero.
        # For U between -delta and -gamma, one is zero, one is positive? Actually if gamma < delta, then for U in (-delta, -gamma), U+delta>0 but U+gamma<0? Let's just use generic formula with rho=1-1e-12 and it should be accurate.
        # Better to use the rho=1-1e-12 approximation but with stable computation. We'll use rho_clip = 1-1e-12.
        return E_relu_relu_generic(alpha, beta, 1 - 1e-12)
    if rho <= -1 + 1e-12:
        return E_relu_relu_generic(alpha, beta, -1 + 1e-12)
    return E_relu_relu_generic(alpha, beta, rho)

def E_relu_relu_generic(alpha, beta, rho):
    # rho is strictly between -1 and 1
    s = np.sqrt(1 - rho**2)
    L = Phi2(alpha, beta, rho)
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    A_val = (beta - rho * alpha) / s
    B_val = (alpha - rho * beta) / s
    Phi_A = norm.cdf(A_val)
    Phi_B = norm.cdf(B_val)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * norm.pdf(B_val)  # = s * phi_b * phi( (alpha - rho*beta)/s )
    return term1 + term2 + term3 + term4

# Test E_relu_relu with MC
np.random.seed(42)
n_test = 200000
for alpha_test, beta_test, rho_test in [(0.3, -0.2, 0.5), (0.3, -0.2, -0.5), (0.0, 0.0, 0.0), (1.0, -1.0, 0.9), (0.3, -0.2, 0.999), (0.3, -0.2, -0.999)]:
    if abs(rho_test) < 1:
        Z = np.random.randn(n_test, 2)
        Z[:,1] = rho_test * Z[:,0] + np.sqrt(1 - rho_test**2) * Z[:,1]
    else:
        Z = np.random.randn(n_test, 2)
        Z[:,1] = np.sign(rho_test) * Z[:,0]
    U = Z[:,0]; V = Z[:,1]
    mc = np.mean(np.maximum(U + alpha_test, 0) * np.maximum(V + beta_test, 0))
    an = E_relu_relu(alpha_test, beta_test, rho_test)
    print(f"alpha={alpha_test:.3f}, beta={beta_test:.3f}, rho={rho_test:.4f}: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")

# Test speed of computing full Cov_h and v2_pred for a given R
# Build R0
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
C1_0 = W1 @ Sigma0 @ W1.T
std1 = np.sqrt(v1)
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

def compute_v2_pred_and_Phi2(R):
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    Phi2_mat = np.zeros((n_h, n_h))
    aa = np.outer(a, a)
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        Phi2_mat[p, p] = norm.cdf(alpha_vec[p])
        for q in range(p+1, n_h):
            rho = R[p, q]
            L = Phi2(alpha_vec[p], alpha_vec[q], rho)
            E_hh = aa[p, q] * E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
            Phi2_mat[p, q] = L
            Phi2_mat[q, p] = L
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred, Cov_h, Phi2_mat

t0 = time.time()
v2_pred0, Cov_h0, Phi2_0 = compute_v2_pred_and_Phi2(R0)
t1 = time.time()
print("\nTime for compute_v2_pred:", t1 - t0)
print("v2_pred0 error: max abs", np.abs(v2_pred0 - v2).max())
print("MSE:", np.mean((v2_pred0 - v2)**2))
