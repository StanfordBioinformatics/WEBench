# WHY: Check exact moment consistency for m1 and m2, and determine the rank and affine subspace dimension of Sigma constrained by v1.
import numpy as np
from scipy.stats import norm

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# 1. Solve W1 @ mu = m1 - b1
mu, residuals, rank_W1, s_W1 = np.linalg.lstsq(W1, m1 - b1, rcond=None)
res_m1 = W1 @ mu + b1 - m1
print("mu recovered:", mu)
print("max |W1 mu + b1 - m1|:", np.max(np.abs(res_m1)), "rel norm:", np.linalg.norm(res_m1) / np.linalg.norm(m1))

# 2. Check m2 = W2 @ E[h] + b2
# h_i = relu(g1_i * s_i + be1_i), s_i ~ N(0, 1)
t = be1 / np.abs(g1)
mu_h = np.abs(g1) * (norm.pdf(t) + t * norm.cdf(t))
res_m2 = W2 @ mu_h + b2 - m2
print("max |W2 mu_h + b2 - m2|:", np.max(np.abs(res_m2)), "rel norm:", np.linalg.norm(res_m2) / np.linalg.norm(m2))

# 3. Linear system for symmetric Sigma (12x12 -> 78 variables) from v1_i = w1_i^T Sigma w1_i
d = W1.shape[1]
idx_i, idx_j = np.triu_indices(d)
n_sym = len(idx_i) # 78
A = np.zeros((W1.shape[0], n_sym))
for row in range(W1.shape[0]):
    w = W1[row]
    vals = w[idx_i] * w[idx_j]
    vals[idx_i != idx_j] *= 2.0
    A[row] = vals

U_A, s_A, Vt_A = np.linalg.svd(A, full_matrices=True)
print(f"\nA shape: {A.shape}, singular values of A (min, max):", s_A[-1], s_A[0])
print("All singular values of A:", np.round(s_A, 6))
rank_A = np.sum(s_A > 1e-10 * s_A[0])
print(f"rank(A) = {rank_A}, nullspace dim = {n_sym - rank_A}")

# Check consistency of A @ x = v1
x_ls, _, _, _ = np.linalg.lstsq(A, v1, rcond=None)
res_v1 = A @ x_ls - v1
print("max |A x_ls - v1|:", np.max(np.abs(res_v1)))

# Also check if x_ls (minimum Frobenius norm solution) is already PSD or not
def vec_to_sym(x):
    S = np.zeros((d, d))
    S[idx_i, idx_j] = x
    S[idx_j, idx_i] = x
    return S

# Wait: svec scaling differs from raw upper-triangular vec; check min-norm in raw vec
S0 = vec_to_sym(x_ls)
print("Eigenvalues of min-norm S0:", np.linalg.eigvalsh(S0))
