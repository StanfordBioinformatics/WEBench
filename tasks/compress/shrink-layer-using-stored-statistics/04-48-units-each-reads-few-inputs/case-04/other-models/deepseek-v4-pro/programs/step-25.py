# WHY: Implement the function to compute Cov(h) from Sigma and compare v2_pred with given v2 for Sigma0.
import numpy as np
from scipy.stats import norm, multivariate_normal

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
be2 = W['be2']

n = 12
p = 48

# Precompute a_i and scale factors
sigma_h = np.abs(g1)
a = be1 / sigma_h  # a_i = be1_i / |g1_i|

# Marginal moments of h
def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

Eh = sigma_h * relu_mean(a)
Var_h = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Function to compute G(a,b,rho) = E[max(0, Z1+a) max(0, Z2+b)]
def G_func(a, b, rho):
    if abs(rho) >= 1.0:
        # degenerate case: rho = 1 => Z1 = Z2
        if rho == 1.0:
            # max(0, Z1+a) max(0, Z1+b) = max(0, Z1 + min(a,b)) * (Z1 + max(a,b))? Not trivial.
            # We'll just use numerical integration for extreme rho, but hopefully not needed.
            return None
        else:
            return None
    # M00
    cov = [[1, rho], [rho, 1]]
    M00 = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov)
    # M10
    delta = np.sqrt(1 - rho**2)
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi_a_rb = norm.cdf((a - rho * b) / delta)
    Phi_b_ra = norm.cdf((b - rho * a) / delta)
    M10 = phi_a * Phi_b_ra + rho * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho * phi_a * Phi_b_ra
    # M11
    phi_a_rb = norm.pdf((a - rho * b) / delta)
    M11 = rho * M00 - rho * b * phi_b * Phi_a_rb - rho * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    return M11 + b * M10 + a * M01 + a * b * M00

# Function to compute Cov(h) from C (correlation matrix of a)
def cov_h_from_C(C):
    # C is 48x48 PSD with 1 on diagonal
    Cov = np.zeros((p, p))
    for i in range(p):
        Cov[i,i] = Var_h[i]
        for k in range(i+1, p):
            r = C[i,k]
            # rho = sign(g1_i g1_k) * r
            rho = np.sign(g1[i] * g1[k]) * r
            G_val = G_func(a[i], a[k], rho)
            Cov[i,k] = sigma_h[i] * sigma_h[k] * (G_val - relu_mean(a[i]) * relu_mean(a[k]))
            Cov[k,i] = Cov[i,k]
    return Cov

# Compute Sigma0 from earlier (particular solution)
triu_idx = np.triu_indices(n)
A = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A[i, j] = w[k]**2
        else:
            A[i, j] = 2 * w[k] * w[l]
alpha_particular, resid, _, _ = np.linalg.lstsq(A, v1, rcond=None)
def vec_to_sym(v):
    S = np.zeros((n,n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S
Sigma0 = vec_to_sym(alpha_particular)

# Compute C0 = correlation matrix from Sigma0
C0 = W1 @ Sigma0 @ W1.T
C0 = C0 / np.sqrt(v1[:, None] * v1[None, :])  # should be correlation

# Compute v2_pred from Sigma0
Cov0 = cov_h_from_C(C0)
v2_pred0 = np.sum(W2 * (Cov0 @ W2.T).T, axis=1)  # diag(W2 @ Cov0 @ W2.T)

print("v2 (given) range:", np.min(v2), np.max(v2))
print("v2_pred0 range:", np.min(v2_pred0), np.max(v2_pred0))
diff0 = v2_pred0 - v2
print("Max absolute diff:", np.max(np.abs(diff0)))
print("Sum of squared diffs:", np.sum(diff0**2))
print("Relative diffs max:", np.max(np.abs(diff0 / v2)))
