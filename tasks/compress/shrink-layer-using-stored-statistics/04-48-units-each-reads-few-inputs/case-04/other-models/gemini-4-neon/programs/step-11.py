# WHY: Independently verify unpermuted Sigma against all original tensors and an independent bivariate-CDF formula, compute optimal (U, V, b), and save /work/answer.npz.
import numpy as np
from scipy.stats import norm, multivariate_normal

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]
rank = int(W["rank"][0])
gate = float(W["gate"][0])

data = np.load("/work/sigma_exact.npz")
Sigma = data["Sigma"]

# 1. Independent check of Sigma symmetry, PD, and v1 = diag(W1 Sigma W1^T)
print("Symmetry error of Sigma:", np.max(np.abs(Sigma - Sigma.T)))
Sigma = 0.5 * (Sigma + Sigma.T)
evals_S = np.linalg.eigvalsh(Sigma)
print("Min/max eigvals of Sigma:", evals_S[0], evals_S[-1])

v1_pred = np.einsum('ij,jk,ik->i', W1, Sigma, W1)
print("max |v1_pred - v1|:", np.max(np.abs(v1_pred - v1)), "max rel:", np.max(np.abs(v1_pred - v1) / v1))

# 2. Independent check of mu and m1, m2
mu, _, _, _ = np.linalg.lstsq(W1, m1 - b1, rcond=None)
print("max |W1 mu + b1 - m1|:", np.max(np.abs(W1 @ mu + b1 - m1)))

assert np.all(g1 > 0), "Expected g1 > 0"
t = be1 / g1
Phi_t = norm.cdf(t)
phi_t = norm.pdf(t)
mu_h = g1 * (phi_t + t * Phi_t)
print("max |W2 mu_h + b2 - m2|:", np.max(np.abs(W2 @ mu_h + b2 - m2)))

# 3. Compute correlation matrix R directly from unpermuted W1, Sigma, v1
R = (W1 @ Sigma @ W1.T) / np.sqrt(np.outer(v1, v1))
print("max |diag(R) - 1|:", np.max(np.abs(np.diag(R) - 1.0)))
print("min/max off-diag R:", np.min(R[~np.eye(48, dtype=bool)]), np.max(R[~np.eye(48, dtype=bool)]))

# Recompute Ch using 128-pt GL directly from unpermuted R
gl_x, gl_w = np.polynomial.legendre.leggauss(128)
gl_u = 0.5 * (gl_x + 1.0)
gl_wt = 0.5 * gl_w

R_clip = np.clip(R, -1.0, 1.0)
asinR = np.arcsin(R_clip)
theta_q = asinR[:, :, None] * gl_u[None, None, :]
s = np.sin(theta_q)
c2 = np.cos(theta_q)**2
t1 = t[:, None]
t2 = t[None, :]
diff2 = (t1 - t2)[:, :, None]**2
sum2  = (t1 + t2)[:, :, None]**2
prod  = (t1 * t2)[:, :, None]
pos = s >= 0.0
num_pos = np.where(diff2 == 0.0, 0.0, diff2 / np.maximum(2.0 * c2, 1e-300))
exp_pos = num_pos + prod / (1.0 + np.maximum(s, 0.0))
num_neg = np.where(sum2 == 0.0, 0.0, sum2 / np.maximum(2.0 * c2, 1e-300))
exp_neg = num_neg - prod / (1.0 - np.minimum(s, 0.0))
exponent = np.where(pos, exp_pos, exp_neg)
integ = np.where(exponent > 700.0, 0.0, np.exp(-np.clip(exponent, -700.0, 700.0)))
G = R_clip * np.outer(Phi_t, Phi_t) + (asinR / (2.0 * np.pi)) * np.einsum('ijq,q->ij', (R_clip[:, :, None] - s) * integ, gl_wt)
diag_var = t * phi_t + (1.0 + t**2) * Phi_t - (phi_t + t * Phi_t)**2
np.fill_diagonal(G, diag_var)
Ch = G * np.outer(g1, g1)
Ch = 0.5 * (Ch + Ch.T)

print("Min/max eigvals of Ch:", np.linalg.eigvalsh(Ch)[0], np.linalg.eigvalsh(Ch)[-1])
v2_pred = np.einsum('ji,ik,jk->j', W2, Ch, W2)
print("max |v2_pred - v2|:", np.max(np.abs(v2_pred - v2)), "max rel:", np.max(np.abs(v2_pred - v2) / v2))

# 4. Completely independent cross-check of 20 off-diagonal Ch entries via closed-form Stein + bivariate normal CDF!
def closed_form_cov(ti, tj, rho):
    if abs(rho) > 1.0 - 1e-12:
        # skip near-degenerate for mvn.cdf
        return None
    Phi2 = multivariate_normal.cdf([ti, tj], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    phi2 = np.exp(-(ti*ti - 2*rho*ti*tj + tj*tj) / (2.0 * (1.0 - rho*rho))) / (2.0 * np.pi * np.sqrt(1.0 - rho*rho))
    u = (tj - rho * ti) / np.sqrt(1.0 - rho*rho)
    v = (ti - rho * tj) / np.sqrt(1.0 - rho*rho)
    E_prod = (rho + ti * tj) * Phi2 + tj * norm.pdf(ti) * norm.cdf(u) + ti * norm.pdf(tj) * norm.cdf(v) + (1.0 - rho*rho) * phi2
    E_i = norm.pdf(ti) + ti * norm.cdf(ti)
    E_j = norm.pdf(tj) + tj * norm.cdf(tj)
    return E_prod - E_i * E_j

rng = np.random.default_rng(123)
max_cf_diff = 0.0
n_chk = 0
while n_chk < 20:
    i, j = rng.integers(0, 48, size=2)
    if i == j or abs(R_clip[i, j]) > 0.999:
        continue
    cf = closed_form_cov(t[i], t[j], R_clip[i, j])
    if cf is not None:
        diff = abs(G[i, j] - cf)
        max_cf_diff = max(max_cf_diff, diff)
        n_chk += 1
print(f"Independent closed-form Stein+MVN.cdf check over {n_chk} pairs: max |G_gl - G_cf| = {max_cf_diff:.3e}")

# 5. Construct globally optimal rank-12 factors (U, V, b)
d2 = g2 / np.sqrt(v2)
A = d2[:, None] * W2 # (96, 48)
M = A @ Ch @ A.T     # (96, 96)
M = 0.5 * (M + M.T)
evals_M, evecs_M = np.linalg.eigh(M)
# Sort descending
order = np.argsort(evals_M)[::-1]
evals_M = evals_M[order]
evecs_M = evecs_M[:, order]

P_r = evecs_M[:, :rank] # (96, 12), orthonormal columns
U0 = P_r / d2[:, None]  # (96, 12)
V0 = P_r.T @ A          # (12, 48)

# Balance column norms of U and row norms of V for numerical cleanliness
u_norms = np.linalg.norm(U0, axis=0)
v_norms = np.linalg.norm(V0, axis=1)
scale = np.sqrt(v_norms / u_norms)
U = (U0 * scale[None, :]).astype(np.float64)
V = (V0 / scale[:, None]).astype(np.float64)
b = (b2 + (W2 - U @ V) @ mu_h).astype(np.float64)

# Verify b == m2 - U @ (V @ mu_h)
b_alt = m2 - U @ (V @ mu_h)
print("\nmax |b - (m2 - U(V mu_h))|:", np.max(np.abs(b - b_alt)))

# Verify exact expected error directly from U, V, b
DeltaW = U @ V - W2
mean_err_vec = d2 * (DeltaW @ mu_h + b - b2)
mean_err_sq = np.dot(mean_err_vec, mean_err_vec)
var_err_sq = np.trace((d2[:, None] * DeltaW) @ Ch @ (d2[:, None] * DeltaW).T)
denom = np.sum(g2**2)
pop_rel_err = (mean_err_sq + var_err_sq) / denom
print(f"Direct exact population error check:")
print(f"  mean_err_sq = {mean_err_sq:.3e}")
print(f"  var_err_sq  = {var_err_sq:.12f}")
print(f"  denom       = {denom:.12f}")
print(f"  pop_rel_err = {pop_rel_err:.12f} (vs tail sum {evals_M[rank:].sum()/denom:.12f}, gate = {gate})")

# Compare with baselines (purely analytically using exact Ch and mu_h)
# Baseline 1: unweighted SVD of W2
uw, sw, vtw = np.linalg.svd(W2, full_matrices=False)
W2_svd = (uw[:, :rank] * sw[:rank]) @ vtw[:rank, :]
err_svd = np.trace((d2[:, None] * (W2_svd - W2)) @ Ch @ (d2[:, None] * (W2_svd - W2)).T) / denom
# Baseline 2: D2-weighted SVD of W2 (ignoring Ch)
ua, sa, vta = np.linalg.svd(A, full_matrices=False)
W2_wsvd = (ua[:, :rank] / d2[:, None]) @ ((sa[:rank, None]) * vta[:rank, :])
err_wsvd = np.trace((d2[:, None] * (W2_wsvd - W2)) @ Ch @ (d2[:, None] * (W2_wsvd - W2)).T) / denom
print(f"\nAnalytical comparison (with optimal bias) on true law:")
print(f"  Unweighted SVD of W2:  rel err = {err_svd:.6f}")
print(f"  D2-weighted SVD of W2: rel err = {err_wsvd:.6f}")
print(f"  Our exact Ch-opt rank-12: rel err = {pop_rel_err:.6f} (gate = {gate})")

# Check limits on U, V, b
print(f"\nTensor checks:")
for name, arr in [("U", U), ("V", V), ("b", b)]:
    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}, finite={np.all(np.isfinite(arr))}, max_abs={np.max(np.abs(arr)):.6f}")

# Save candidate answer
np.savez("/work/answer.npz", U=U, V=V, b=b)
# Also save mu and Sigma for verification script (not submitted)
np.savez("/work/law_params.npz", mu=mu, Sigma=Sigma, mu_h=mu_h, Ch=Ch)
print("\nSaved /work/answer.npz successfully.")
