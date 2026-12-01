# WHY: Implement and test the computation of Cov(h) and v2_pred for a given Sigma.
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

# Load weights
W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']

# Compute mu exactly
rhs_mu = m1 - b1
mu, _, _, _ = np.linalg.lstsq(W1, rhs_mu, rcond=None)

# Compute the particular solution S0 for v1
def sym_to_vec(Sigma):
    idx = np.triu_indices(12)
    return Sigma[idx]

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    idx = np.triu_indices(12)
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

idx = np.triu_indices(12)
A = np.zeros((48, 78))
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A[i, k] = W1[i, p] * W1[i, q]
        else:
            A[i, k] = 2 * W1[i, p] * W1[i, q]  # because symmetric

S0, residuals, rank_A, s_A = np.linalg.lstsq(A, v1, rcond=None)
Sigma0 = vec_to_sym(S0)
print("S0 computed, rank of A:", rank_A)
print("Min eig of Sigma0:", np.linalg.eigvalsh(Sigma0).min())

# Compute nullspace of A
from scipy.linalg import null_space
N = null_space(A)  # 78 x 56
print("Nullspace shape:", N.shape)  # should be (78, 56)

# Function to compute bivariate moment E[max(0,U+alpha) max(0,V+beta)]
def E_relu_relu(alpha, beta, rho):
    # handle degenerate rho
    if abs(rho) > 1 - 1e-12:
        rho = np.sign(rho) * (1 - 1e-12)
    s = np.sqrt(1 - rho**2)
    # bivariate normal CDF
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([alpha, beta])
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    # handle s=0? not possible since rho<1
    Phi_b_given_a = norm.cdf((beta - rho * alpha) / s)
    Phi_a_given_b = norm.cdf((alpha - rho * beta) / s)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_a_given_b
    term3 = beta * phi_a * Phi_b_given_a
    term4 = s * phi_b * norm.pdf((alpha - rho * beta) / s)
    E = term1 + term2 + term3 + term4
    return E

# Test E_relu_relu with MC for a few cases
np.random.seed(0)
for alpha, beta, rho in [(0.3, -0.2, 0.5), (0.3, -0.2, -0.5), (0.0, 0.0, 0.5), (1.0, -1.0, 0.9)]:
    n = 200000
    Z = np.random.randn(n, 2)
    Z[:,1] = rho * Z[:,0] + np.sqrt(1-rho**2) * Z[:,1]
    U = Z[:,0]; V = Z[:,1]
    mc = np.mean(np.maximum(U+alpha, 0) * np.maximum(V+beta, 0))
    an = E_relu_relu(alpha, beta, rho)
    print(f"alpha={alpha:.3f}, beta={beta:.3f}, rho={rho:.3f}: MC={mc:.6f}, an={an:.6f}, diff={mc-an:.6f}")

# Compute Cov(h) for t=0
t = np.zeros(N.shape[1])
S = S0 + N @ t
Sigma = vec_to_sym(S)
C1 = W1 @ Sigma @ W1.T
# check diag matches v1
print("Max error in diag(C1) vs v1:", np.abs(np.diag(C1) - v1).max())

# Correlation matrix R
R = C1 / np.sqrt(v1[:,None] * v1[None,:])
print("R diag min/max:", np.diag(R).min(), np.diag(R).max())

# Compute E[h] analytically (marginal)
a = g1
alpha_vec = be1 / a  # actually be1 / g1? Wait, h = relu(g1*s + be1) = g1 * relu(s + be1/g1). So alpha = be1/g1.
alpha_vec = be1 / g1
# marginal E[h]
def E_relu(alpha):
    # E[max(0, U+alpha)] for U~N(0,1)
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)
Eh_marg = a * E_relu(alpha_vec)  # because h = a * relu(U+alpha)
print("E[h] marginal:", Eh_marg[:5])

# Compute Cov(h) for all pairs
n_h = 48
Cov_h = np.zeros((n_h, n_h))
t0 = time.time()
for p in range(n_h):
    for q in range(p, n_h):
        alpha_p = alpha_vec[p]
        alpha_q = alpha_vec[q]
        rho = R[p, q]
        E_hh = a[p] * a[q] * E_relu_relu(alpha_p, alpha_q, rho)
        # marginal means
        if p == q:
            Eh_p = Eh_marg[p]
            Cov_h[p, p] = E_hh - Eh_p**2
        else:
            Eh_p = Eh_marg[p]
            Eh_q = Eh_marg[q]
            Cov_h[p, q] = E_hh - Eh_p * Eh_q
            Cov_h[q, p] = Cov_h[p, q]
t1 = time.time()
print("Time to compute Cov_h:", t1 - t0)
print("Cov_h diagonal vs analytic Varh:")
Varh_analytic = a**2 * (E_relu(alpha_vec)**2? Wait, we need analytic Varh. Let's compute properly.
# Analytic Varh
def Var_relu(alpha):
    # Var(max(0, U+alpha))
    E = alpha * norm.cdf(alpha) + norm.pdf(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2
Varh_analytic = a**2 * Var_relu(alpha_vec)
print("Max diff diag Cov_h vs Varh_analytic:", np.abs(np.diag(Cov_h) - Varh_analytic).max())

# Now compute v2_pred
v2_pred = np.diag(W2 @ Cov_h @ W2.T)
print("v2_pred vs actual v2:")
print("Max relative diff:", np.abs(v2_pred - v2).max() / v2.max())
print("Mean relative diff:", np.mean(np.abs(v2_pred - v2) / v2))
print("Max absolute diff:", np.abs(v2_pred - v2).max())
