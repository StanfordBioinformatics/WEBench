# WHY: Solve for mu from m1, verify the exact formula for E[h] against m2, and analyze the linear constraints from v1 on Sigma.
import numpy as np
from scipy.stats import norm

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

# 1. Solve W1 @ mu = m1 - b1
mu, residuals, rank_W1, s_W1 = np.linalg.lstsq(W1, m1 - b1, rcond=None)
res_m1 = W1 @ mu + b1 - m1
print("mu:", np.round(mu, 6))
print("m1 max abs residual:", np.max(np.abs(res_m1)), "rel:", np.linalg.norm(res_m1) / np.linalg.norm(m1))

# 2. Compute exact E[h] from g1, be1 and check against m2
alpha = be1 / g1
mu_h = g1 * (alpha * norm.cdf(alpha) + norm.pdf(alpha))
m2_pred = W2 @ mu_h + b2
res_m2 = m2_pred - m2
print("m2 max abs residual:", np.max(np.abs(res_m2)), "rel:", np.linalg.norm(res_m2) / np.linalg.norm(m2))

# 3. Linear system for symmetric 12x12 Sigma (78 parameters) from v1[i] = w1_i^T Sigma w1_i
d = 12
idx_u = np.triu_indices(d)
n_sym = len(idx_u[0])  # 78
A_v1 = np.zeros((48, n_sym))
for i in range(48):
    w = W1[i]
    M = np.outer(w, w)
    # off-diagonals appear twice
    vec = M[idx_u].copy()
    off = idx_u[0] != idx_u[1]
    vec[off] *= 2.0
    A_v1[i] = vec

s_A = np.linalg.svd(A_v1, compute_uv=False)
print("\nA_v1 shape:", A_v1.shape, "rank:", np.sum(s_A > 1e-10))
print("A_v1 singular values (min/max):", s_A.min(), s_A.max())
print("A_v1 smallest 10 singular values:", np.round(s_A[-10:], 6))

# Check smallest v1 rows and how they relate to W1
order = np.argsort(v1)
print("\nSmallest 15 values of v1 and ||w1_i||^2:")
for idx in order[:15]:
    wn2 = np.dot(W1[idx], W1[idx])
    print(f"  i={idx:2d}: v1={v1[idx]:.8f}, ||w||^2={wn2:.6f}, v1/||w||^2={v1[idx]/wn2:.8f}")
print("Largest 5 values of v1 and ||w1_i||^2:")
for idx in order[-5:]:
    wn2 = np.dot(W1[idx], W1[idx])
    print(f"  i={idx:2d}: v1={v1[idx]:.8f}, ||w||^2={wn2:.6f}, v1/||w||^2={v1[idx]/wn2:.8f}")
