# WHY: Inspect weight arrays, check exact first-moment equations (m1, m2), and analyze the linear constraints on Sigma from v1.
import numpy as np
from scipy.stats import norm

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"{k:6s}: shape={str(arr.shape):10s} dtype={arr.dtype} min={np.min(arr):.6g} max={np.max(arr):.6g} norm={np.linalg.norm(arr):.6g}")

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]
rank = int(W["rank"].item())
gate = float(W["gate"].item())
print(f"\nrank={rank}, gate={gate}")

# 1. Check SVD of W1 and solve W1 @ mu + b1 = m1
s_W1 = np.linalg.svd(W1, compute_uv=False)
print("\nW1 singular values:", np.round(s_W1, 6))
mu, resid, r_W1, _ = np.linalg.lstsq(W1, m1 - b1, rcond=None)
err_m1 = np.linalg.norm(W1 @ mu + b1 - m1) / np.linalg.norm(m1)
print(f"mu recovery rel err on m1: {err_m1:.3e}")
print("mu:", np.round(mu, 6))

# 2. Check exact analytical formula for E[h] and m2 = W2 @ E[h] + b2
abs_g1 = np.abs(g1)
print(f"\nmin(|g1|)={np.min(abs_g1):.6g}, min(v1)={np.min(v1):.6g}, min(|g2|)={np.min(np.abs(g2)):.6g}, min(v2)={np.min(v2):.6g}")
c = np.where(abs_g1 > 0, be1 / abs_g1, 0.0)
mu_h = np.where(abs_g1 > 0, abs_g1 * (c * norm.cdf(c) + norm.pdf(c)), np.maximum(be1, 0.0))
m2_pred = W2 @ mu_h + b2
err_m2 = np.linalg.norm(m2_pred - m2) / np.linalg.norm(m2)
max_rel_m2 = np.max(np.abs(m2_pred - m2) / np.maximum(np.abs(m2), 1e-15))
print(f"m2 analytical check: rel_l2={err_m2:.3e}, max_rel={max_rel_m2:.3e}")

# 3. Analyze the linear map L(Sigma)_i = w1_i^T Sigma w1_i = v1_i on symmetric 12x12 matrices (dim 78)
d = W1.shape[1]
idx_i, idx_j = np.triu_indices(d)
n_sym = len(idx_i) # 78
A_v1 = np.zeros((W1.shape[0], n_sym))
for r in range(W1.shape[0]):
    w = W1[r]
    for k, (i, j) in enumerate(zip(idx_i, idx_j)):
        A_v1[r, k] = w[i] * w[j] * (1.0 if i == j else 2.0)

s_Av1 = np.linalg.svd(A_v1, compute_uv=False)
print(f"\nA_v1 shape={A_v1.shape}, singular values (min={s_Av1[-1]:.6g}, max={s_Av1[0]:.6g}):")
print(np.round(s_Av1, 6))
print("Number of sv > 1e-10:", np.sum(s_Av1 > 1e-10))

# Also check singular values of W2 and D @ W2 (for baseline comparison)
D = g2 / np.sqrt(v2)
DW2 = D[:, None] * W2
s_W2 = np.linalg.svd(W2, compute_uv=False)
s_DW2 = np.linalg.svd(DW2, compute_uv=False)
print("\nW2 singular values:", np.round(s_W2[:16], 4), "...", np.round(s_W2[-4:], 4))
print("D*W2 singular values:", np.round(s_DW2[:16], 4), "...", np.round(s_DW2[-4:], 4))
# Check diagonal variance of h: Var(h_i) = E[h_i^2] - E[h_i]^2
Eh2 = np.where(abs_g1 > 0, (g1**2) * ((1.0 + c**2) * norm.cdf(c) + c * norm.pdf(c)), np.maximum(be1, 0.0)**2)
var_h = Eh2 - mu_h**2
print(f"\nvar_h: min={np.min(var_h):.6g}, max={np.max(var_h):.6g}")
print("Check if v2 matches uncorrelated h (W2**2 @ var_h):")
v2_uncorr = (W2**2) @ var_h
print("rel diff v2 vs uncorrelated h:", np.linalg.norm(v2 - v2_uncorr) / np.linalg.norm(v2))
print("ratio v2 / v2_uncorr: min=", np.min(v2 / v2_uncorr), "max=", np.max(v2 / v2_uncorr))
