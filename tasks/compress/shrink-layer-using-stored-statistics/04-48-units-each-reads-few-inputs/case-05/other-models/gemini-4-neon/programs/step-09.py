# WHY: Check full 144x78 Jacobian at recovered Sigma for local uniqueness, verify /work/answer.npz integrity, and save Gaussian input batches from N(mu, Sigma) for EXECUTE verification.
import numpy as np
from scipy.stats import norm
from scipy.special import owens_t

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]

Sigma = np.load("/work/Sigma_best.npy")
mu, _, _, _ = np.linalg.lstsq(W1, m1 - b1, rcond=None)

def bvnorm_cdf(h, k, rho):
    h, k, rho = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float), np.asarray(rho, float))
    out = np.empty_like(rho)
    m_pos1 = rho >= 1.0 - 1e-15
    m_neg1 = rho <= -1.0 + 1e-15
    m_mid = ~(m_pos1 | m_neg1)
    if np.any(m_pos1):
        out[m_pos1] = norm.cdf(np.minimum(h[m_pos1], k[m_pos1]))
    if np.any(m_neg1):
        out[m_neg1] = np.maximum(norm.cdf(h[m_neg1]) + norm.cdf(k[m_neg1]) - 1.0, 0.0)
    if np.any(m_mid):
        hm, km, rm = h[m_mid], k[m_mid], rho[m_mid]
        s = np.sqrt(1.0 - rm * rm)
        res = np.empty_like(rm)
        z_h = (hm == 0.0)
        z_k = (km == 0.0)
        both_z = z_h & z_k
        only_h = z_h & (~z_k)
        only_k = (~z_h) & z_k
        neither = (~z_h) & (~z_k)
        if np.any(both_z):
            res[both_z] = 0.25 + np.arcsin(rm[both_z]) / (2.0 * np.pi)
        if np.any(only_h):
            res[only_h] = 0.5 * norm.cdf(km[only_h]) + owens_t(km[only_h], rm[only_h] / s[only_h])
        if np.any(only_k):
            res[only_k] = 0.5 * norm.cdf(hm[only_k]) + owens_t(hm[only_k], rm[only_k] / s[only_k])
        if np.any(neither):
            hh, kk, rr, ss = hm[neither], km[neither], rm[neither], s[neither]
            ah = (kk / hh - rr) / ss
            ak = (hh / kk - rr) / ss
            delta = np.where(hh * kk < 0.0, 0.5, 0.0)
            res[neither] = 0.5 * (norm.cdf(hh) + norm.cdf(kk)) - owens_t(hh, ah) - owens_t(kk, ak) - delta
        out[m_mid] = res
    return out

# Compute full 144 x 78 Jacobian of (v1, v2) wrt symmetric entries of Sigma at Sigma_best
c = be1 / np.abs(g1)
sgn_g1 = np.sign(g1)
U1 = (sgn_g1 / np.sqrt(v1))[:, None] * W1
rho = np.clip(U1 @ Sigma @ U1.T, -1.0, 1.0)
np.fill_diagonal(rho, 1.0)
Phi2 = bvnorm_cdf(c[:, None], c[None, :], rho)
dSh = np.outer(np.abs(g1), np.abs(g1)) * Phi2

# Note: at fixed v1, drho_{ik}/dSigma = (1/sqrt(v1_i v1_k)) * w1_i w1_k^T (and when v1 varies with Sigma,
# we include v1 directly as equations, so full Jacobian wrt Sigma keeping v1_pred = diag(W1 Sigma W1^T) has exact rank!)
idx_i, idx_j = np.triu_indices(12)
J_v1 = np.zeros((48, 78))
for r in range(48):
    w = W1[r]
    for k, (p, q) in enumerate(zip(idx_i, idx_j)):
        J_v1[r, k] = (w[p] * w[q] * (1.0 if p == q else 2.0)) / v1[r]

# For v2 holding v1 fixed at stored v1 (since J_v1 enforces dv1 = 0 in the nullspace of J_v1):
W2_U1 = W2[:, :, None] * U1[None, :, :]
G_all = np.einsum('jip,ik,jkq->jpq', W2_U1, dSh, W2_U1)
J_v2 = np.zeros((96, 78))
for k, (p, q) in enumerate(zip(idx_i, idx_j)):
    mult = 1.0 if p == q else 2.0
    J_v2[:, k] = mult * G_all[:, p, q] / v2

J_full = np.vstack([J_v1, J_v2])
sv_full = np.linalg.svd(J_full, compute_uv=False)
print(f"Full 144x78 Jacobian at Sigma_best: rank={np.sum(sv_full > 1e-10)}/78, max_sv={sv_full[0]:.4g}, min_sv={sv_full[-1]:.4g}, cond={sv_full[0]/sv_full[-1]:.3g}")
print("Smallest 8 singular values of J_full:", np.round(sv_full[-8:], 6))

# Check /work/answer.npz contents
ans = np.load("/work/answer.npz")
print("\n/work/answer.npz keys:", sorted(ans.files))
for k in sorted(ans.files):
    a = ans[k]
    print(f"  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, max_abs={np.max(np.abs(a)):.6f}")

# Generate 3 batches of 8 i.i.d. inputs from N(mu, Sigma) for EXECUTE sanity verification
rng = np.random.default_rng(2026)
L_S = np.linalg.cholesky(Sigma)
for batch in range(3):
    X = mu[None, :] + rng.standard_normal((8, 12)) @ L_S.T
    path = f"/work/eval_x{batch}.npy"
    np.save(path, X.astype(np.float64))
    print(f"Saved {path}: shape={X.shape}, max_abs={np.max(np.abs(X)):.4f}")
