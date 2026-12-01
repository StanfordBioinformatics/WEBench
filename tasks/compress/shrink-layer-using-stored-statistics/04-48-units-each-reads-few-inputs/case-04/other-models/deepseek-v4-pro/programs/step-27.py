# WHY: Precompute arrays needed for optimization.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space, pinv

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
q = 96

# Compute mu
mu = pinv(W1) @ (m1 - b1)
print("mu:", mu)

# Precompute marginal parameters
sigma_h = np.abs(g1)
a = be1 / sigma_h  # threshold parameters

# Functions for marginal moments of ReLU
def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Particular solution for Sigma (v1 constraint)
triu_idx = np.triu_indices(n)
A_mat = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A_mat[i, j] = w[k]**2
        else:
            A_mat[i, j] = 2 * w[k] * w[l]

alpha_particular = np.linalg.lstsq(A_mat, v1, rcond=None)[0]

def vec_to_sym(v):
    S = np.zeros((n, n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S

Sigma0 = vec_to_sym(alpha_particular)

# Nullspace basis
N = null_space(A_mat)  # 78 x 57
# Convert each column to a symmetric matrix
N_mat = []
for k in range(N.shape[1]):
    N_mat.append(vec_to_sym(N[:, k]))

# Precompute C0 and C_k
C0 = W1 @ Sigma0 @ W1.T
C0 = C0 / np.sqrt(v1[:, None] * v1[None, :])

Ck_list = []
for k in range(N.shape[1]):
    Ck = W1 @ N_mat[k] @ W1.T
    Ck = Ck / np.sqrt(v1[:, None] * v1[None, :])
    Ck_list.append(Ck)

# Sign matrix for correlations
Sgn = np.sign(g1[:, None] * g1[None, :])

# Indices for off-diagonals (upper triangle)
iu = np.triu_indices(p, k=1)
num_pairs = len(iu[0])
print("Number of off-diagonal pairs:", num_pairs)

# Precompute a_i, a_k for each pair
a_i = a[iu[0]]
a_k = a[iu[1]]
sigma_i = sigma_h[iu[0]]
sigma_k = sigma_h[iu[1]]

# We'll need to compute G(a_i, a_k, rho) for each pair.
# We can precompute the marginal moments for each pair
mu_i_marg = mu_h_marg[iu[0]]
mu_k_marg = mu_h_marg[iu[1]]

# Function to compute G given a,b,rho
def G_func(a, b, rho):
    # handle extreme rho
    if abs(rho) >= 1.0:
        rho = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    cov = [[1, rho], [rho, 1]]
    M00 = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov)
    delta = np.sqrt(1 - rho**2)
    phi_a = norm.pdf(a)
    phi_b = norm.pdf(b)
    Phi_a_rb = norm.cdf((a - rho * b) / delta)
    Phi_b_ra = norm.cdf((b - rho * a) / delta)
    M10 = phi_a * Phi_b_ra + rho * phi_b * Phi_a_rb
    M01 = phi_b * Phi_a_rb + rho * phi_a * Phi_b_ra
    phi_a_rb = norm.pdf((a - rho * b) / delta)
    M11 = rho * M00 - rho * b * phi_b * Phi_a_rb - rho * a * phi_a * Phi_b_ra + delta * phi_b * phi_a_rb
    return M11 + b * M10 + a * M01 + a * b * M00

# We'll test G_func on a few values
print("Test G_func:", G_func(0.0, 0.0, 0.5))
print("Test G_func2:", G_func(1.0, -0.5, 0.3))
# Check against earlier numerical
# For (0,0,0.5) we had G = 0.30449889
print("Expected G(0,0,0.5) = 0.30449889")
