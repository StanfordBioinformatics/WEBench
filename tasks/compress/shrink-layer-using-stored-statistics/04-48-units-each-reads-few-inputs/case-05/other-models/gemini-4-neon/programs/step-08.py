# WHY: Compute exact Sigma_h from recovered Sigma, construct optimal rank-12 (U, V, b), verify population relative squared error vs gate=0.07332, and check conditioning and baselines.
import numpy as np
from scipy.stats import norm
from scipy.special import owens_t
import networkx as nx

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]
rank = int(W["rank"].item())
gate = float(W["gate"].item())

Sigma = np.load("/work/Sigma_best.npy")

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

def relu_second_moment(c1, c2, rho):
    c1, c2, rho = np.broadcast_arrays(np.asarray(c1, float), np.asarray(c2, float), np.asarray(rho, float))
    phi2_cdf = bvnorm_cdf(c1, c2, rho)
    out = np.empty_like(rho)
    m_pos1 = rho >= 1.0 - 1e-15
    m_neg1 = rho <= -1.0 + 1e-15
    m_mid = ~(m_pos1 | m_neg1)
    if np.any(m_pos1):
        a = np.minimum(c1[m_pos1], c2[m_pos1])
        b = np.maximum(c1[m_pos1], c2[m_pos1])
        out[m_pos1] = (a * b + 1.0) * norm.cdf(a) + b * norm.pdf(a)
    if np.any(m_neg1):
        a, b = c1[m_neg1], c2[m_neg1]
        pos = (a + b) > 0.0
        val = np.zeros_like(a)
        if np.any(pos):
            ap, bp = a[pos], b[pos]
            val[pos] = (ap * bp - 1.0) * (norm.cdf(ap) + norm.cdf(bp) - 1.0) + bp * norm.pdf(ap) + ap * norm.pdf(bp)
        out[m_neg1] = val
    if np.any(m_mid):
        a, b, r = c1[m_mid], c2[m_mid], rho[m_mid]
        s = np.sqrt(1.0 - r * r)
        t1 = (b - r * a) / s
        t2 = (a - r * b) / s
        q = (a * a - 2.0 * r * a * b + b * b) / (2.0 * (1.0 - r * r))
        term_pdf = (s / (2.0 * np.pi)) * np.exp(-q)
        out[m_mid] = (a * b + r) * phi2_cdf[m_mid] + b * norm.pdf(a) * norm.cdf(t1) + a * norm.pdf(b) * norm.cdf(t2) + term_pdf
    return out

c = be1 / np.abs(g1)
sgn_g1 = np.sign(g1)
mu_h = np.abs(g1) * (c * norm.cdf(c) + norm.pdf(c))
U1 = (sgn_g1 / np.sqrt(v1))[:, None] * W1
g_outer = np.outer(np.abs(g1), np.abs(g1))
Eh_outer = np.outer(mu_h, mu_h)

def get_Sigma_h(S):
    rho = U1 @ S @ U1.T
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    M2 = relu_second_moment(c[:, None], c[None, :], rho)
    Sh = g_outer * M2 - Eh_outer
    return 0.5 * (Sh + Sh.T)

Sigma_h = get_Sigma_h(Sigma)
eigs_Sh = np.linalg.eigvalsh(Sigma_h)
print("Sigma_h eigenvalues (smallest 10):", np.round(eigs_Sh[:10], 8))
print("Sigma_h eigenvalues (largest 16):", np.round(eigs_Sh[-16:][::-1], 6))

# Compute Cov(y) = D W2 Sigma_h W2^T D
d_vec = g2 / np.sqrt(v2)
DW2 = d_vec[:, None] * W2  # (96, 48)
Cov_y = DW2 @ Sigma_h @ DW2.T
Cov_y = 0.5 * (Cov_y + Cov_y.T)

# Check trace(Cov_y) == sum(g2^2)
tr_Covy = np.trace(Cov_y)
sum_g2sq = np.sum(g2**2)
print(f"\ntrace(Cov_y) = {tr_Covy:.15f}")
print(f"sum(g2^2)    = {sum_g2sq:.15f}")
print(f"rel diff     = {abs(tr_Covy - sum_g2sq)/sum_g2sq:.3e}")

# Eigendecomposition of Cov_y (top 12 eigenvalues & eigenvectors)
evals, evecs = np.linalg.eigh(Cov_y)
evals = evals[::-1]
evecs = evecs[:, ::-1]
print("\nTop 20 eigenvalues of Cov(y) (= squared singular values of D W2 Sigma_h^{1/2}):")
print(np.round(evals[:20], 6))
print("Eigenvalues 20..48:")
print(np.round(evals[20:48], 6))

opt_err = np.sum(evals[rank:]) / tr_Covy
print(f"\n>>> OPTIMAL POPULATION RELATIVE SQUARED ERROR (rank={rank}): {opt_err:.8f}")
print(f">>> GATE:                                                     {gate:.8f}")
print(f">>> MARGIN (gate - opt_err):                                  {gate - opt_err:.8f} ({(gate - opt_err)/gate*100:.2f}% below gate)")

# Also check error for ranks 1..16
print("\nOptimal population error by rank r:")
for r in [2, 4, 6, 8, 10, 11, 12, 13, 14, 16]:
    print(f"  r={r:2d}: err={np.sum(evals[r:])/tr_Covy:.6f}")

# Construct optimal U, V, b!
P12 = evecs[:, :rank]  # (96, 12), orthonormal columns
A_opt = (P12 / d_vec[:, None]) @ (P12.T @ DW2)  # (96, 48), rank 12

# Verify exact population error directly from A_opt:
diff_W = A_opt - W2
err_direct = np.trace((d_vec[:, None] * diff_W) @ Sigma_h @ (d_vec[:, None] * diff_W).T) / tr_Covy
print(f"\nDirect trace error check for A_opt: {err_direct:.12f} (diff from spectral: {abs(err_direct - opt_err):.3e})")

# Balanced factorization via thin SVD of A_opt:
Ua, Sa, Vta = np.linalg.svd(A_opt, full_matrices=False)
print("Singular values of A_opt (first 15):", np.round(Sa[:15], 8))
sqrt_S = np.sqrt(Sa[:rank])
U = Ua[:, :rank] * sqrt_S[None, :]     # (96, 12)
V = sqrt_S[:, None] * Vta[:rank, :]    # (12, 48)
b = m2 - U @ (V @ mu_h)                # (96,)

# Verify reconstruction and bias cancellation
print(f"||U @ V - A_opt||_F / ||A_opt||_F = {np.linalg.norm(U @ V - A_opt)/np.linalg.norm(A_opt):.3e}")
b_alt = b2 + (W2 - U @ V) @ mu_h
print(f"||b - (b2 + (W2 - UV) mu_h)||_2   = {np.linalg.norm(b - b_alt):.3e}")
print(f"max|U|={np.max(np.abs(U)):.6f}, max|V|={np.max(np.abs(V)):.6f}, max|b|={np.max(np.abs(b)):.6f}")

# Compare baselines evaluated under the TRUE Sigma_h!
def eval_pop_err(A_cand, b_cand):
    dW = A_cand - W2
    db = b_cand - b2
    bias_term = np.sum((d_vec * (dW @ mu_h + db))**2)
    var_term = np.trace((d_vec[:, None] * dW) @ Sigma_h @ (d_vec[:, None] * dW).T)
    return (bias_term + var_term) / tr_Covy

# Baseline 1: plain SVD of W2 with optimal bias
Uw, Sw, Vtw = np.linalg.svd(W2, full_matrices=False)
A_svd_W2 = (Uw[:, :rank] * Sw[:rank]) @ Vtw[:rank, :]
print(f"\nBaseline 1 (plain SVD of W2):            pop err = {eval_pop_err(A_svd_W2, m2 - A_svd_W2 @ mu_h):.6f}")

# Baseline 2: weighted SVD of D*W2 with diagonal var(h)
var_h = np.diag(Sigma_h)
M_diag = DW2 * np.sqrt(var_h)[None, :]
Ud, Sd, Vtd = np.linalg.svd(M_diag, full_matrices=False)
Pd = Ud[:, :rank]
A_diag = (Pd / d_vec[:, None]) @ (Pd.T @ DW2)
print(f"Baseline 2 (D*W2*sqrt(diag(Sigma_h))):   pop err = {eval_pop_err(A_diag, m2 - A_diag @ mu_h):.6f}")

# Baseline 3: using ONLY v1 (block-diagonal Sigma_bd, zero cross-block cov)
nz_W1 = np.abs(W1) > 1e-12
G = nx.Graph()
G.add_nodes_from(range(12))
for r in range(48):
    cols = np.where(nz_W1[r])[0]
    for i in cols:
        for j in cols:
            if i < j:
                G.add_edge(i, j)
blocks = [sorted(list(c)) for c in nx.connected_components(G)]
Sigma_bd = np.zeros((12, 12))
for blk in blocks:
    for ci in blk:
        for cj in blk:
            Sigma_bd[ci, cj] = Sigma[ci, cj]
Sh_bd = get_Sigma_h(Sigma_bd)
Cov_y_bd = DW2 @ Sh_bd @ DW2.T
_, ev_bd = np.linalg.eigh(0.5*(Cov_y_bd + Cov_y_bd.T))
P_bd = ev_bd[:, ::-1][:, :rank]
A_bd = (P_bd / d_vec[:, None]) @ (P_bd.T @ DW2)
print(f"Baseline 3 (v1-only block-diag Sigma):   pop err = {eval_pop_err(A_bd, m2 - A_bd @ mu_h):.6f}")

# Baseline 4: Optimal using full recovered Sigma (v1 + v2)
print(f"OUR OPTIMAL (full Sigma from v1 + v2):   pop err = {eval_pop_err(U @ V, b):.6f}")

np.savez("/work/answer.npz", U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
print("\nSaved /work/answer.npz")
