# WHY: Compute v2_pred for Sigma0 with robust bivariate CDF and see the discrepancy with v2.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

# mu (not needed for Cov_h)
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

# Nullspace of A
N = null_space(A)  # 78 x 56
print("N shape:", N.shape)

# Precompute a and alpha for h
a = g1  # scaling
alpha = be1 / g1  # bias for standard normal

# Marginal moments of h
def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

Eh_marg = a * E_relu(alpha)
Varh_marg = a**2 * Var_relu(alpha)

# Robust bivariate normal CDF
def bivariate_cdf(h, k, rho):
    """P(U <= h, V <= k) for standard bivariate normal with correlation rho."""
    if abs(rho) > 1 - 1e-12:
        # degenerate case
        if rho >= 1 - 1e-12:
            # U = V
            return norm.cdf(min(h, k))
        else:  # rho <= -1 + 1e-12
            # U = -V
            # P(U <= h, -U <= k) = P(-k <= U <= h)
            if h < -k:
                return 0.0
            else:
                return max(0.0, norm.cdf(h) - norm.cdf(-k))
    # regular case
    cov = np.array([[1.0, rho], [rho, 1.0]])
    mn = multivariate_normal(mean=[0.0, 0.0], cov=cov, allow_singular=True)
    return mn.cdf([h, k])

def E_relu_relu(alpha, beta, rho):
    """E[max(0,U+alpha) max(0,V+beta)] for standard bivariate normal with corr rho."""
    if abs(rho) > 1 - 1e-12:
        rho_clipped = np.sign(rho) * (1 - 1e-12)
    else:
        rho_clipped = rho
    # Use the formula we derived
    L = bivariate_cdf(alpha, beta, rho_clipped)  # Phi2(alpha, beta; rho)
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    s = np.sqrt(1 - rho_clipped**2)
    # handle s=0? not possible since rho_clipped < 1
    A = (beta - rho_clipped * alpha) / s
    B = (alpha - rho_clipped * beta) / s
    Phi_A = norm.cdf(A)
    Phi_B = norm.cdf(B)
    term1 = L * (rho_clipped + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * norm.pdf(B)  # note norm.pdf(B) = norm.pdf(-B) = phi( (alpha - rho*beta)/s )
    # Actually term4 is s * phi_b * phi( (alpha - rho*beta)/s ) = s * phi_b * norm.pdf(B)
    return term1 + term2 + term3 + term4

# Test the function against MC for a few cases
np.random.seed(42)
n_test = 100000
for alpha_test, beta_test, rho_test in [(0.3, -0.2, 0.5), (0.3, -0.2, -0.5), (0.0, 0.0, 0.0), (1.0, -1.0, 0.9), (0.3, -0.2, 0.9999)]:
    Z = np.random.randn(n_test, 2)
    Z[:,1] = rho_test * Z[:,0] + np.sqrt(1 - rho_test**2) * Z[:,1]
    U = Z[:,0]; V = Z[:,1]
    mc = np.mean(np.maximum(U + alpha_test, 0) * np.maximum(V + beta_test, 0))
    an = E_relu_relu(alpha_test, beta_test, rho_test)
    print(f"Test: alpha={alpha_test:.3f}, beta={beta_test:.3f}, rho={rho_test:.4f}: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")

# Now compute v2_pred for a given t
def compute_v2_pred(t):
    S = S0 + N @ t
    Sigma = vec_to_sym(S)
    C1 = W1 @ Sigma @ W1.T
    std1 = np.sqrt(np.diag(C1))
    # Clip std1 to avoid division by zero (should be >0)
    # Form correlation matrix
    R = C1 / np.outer(std1, std1)
    # Clip R to [-1+1e-12, 1-1e-12] for safety
    R = np.clip(R, -1+1e-12, 1-1e-12)
    n_h = 48
    Cov_h = np.zeros((n_h, n_h))
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        for q in range(p+1, n_h):
            rho = R[p, q]
            E_hh = a[p] * a[q] * E_relu_relu(alpha[p], alpha[q], rho)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred, Cov_h

t0 = time.time()
v2_pred0, Cov_h0 = compute_v2_pred(np.zeros(N.shape[1]))
t1 = time.time()
print("\nTime for compute_v2_pred:", t1 - t0)
print("v2_pred0 vs actual v2:")
print("Max absolute diff:", np.abs(v2_pred0 - v2).max())
print("Mean absolute diff:", np.mean(np.abs(v2_pred0 - v2)))
print("Max relative diff:", np.max(np.abs(v2_pred0 - v2) / v2))
print("Mean relative diff:", np.mean(np.abs(v2_pred0 - v2) / v2))
