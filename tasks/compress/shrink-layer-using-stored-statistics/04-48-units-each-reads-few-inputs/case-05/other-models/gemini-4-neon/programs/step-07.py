# WHY: Solve for Sigma = L_bd @ (F @ F.T) @ L_bd.T using unconstrained factor F in R^{12x12} with trust-region Gauss-Newton and exact Jacobian so the solver can smoothly approach the PSD cone boundary.
import numpy as np
from scipy.stats import norm
from scipy.special import owens_t
from scipy.optimize import least_squares
import networkx as nx

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2, g2, be2 = W["W2"], W["v2"], W["g2"], W["be2"]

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
    return out, phi2_cdf

# 1. Blocks and block Cholesky L_bd from v1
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
blocks.sort(key=lambda b: (len(b), b))

L_bd = np.zeros((12, 12))
for b in blocks:
    rows = [r for r in range(48) if set(np.where(nz_W1[r])[0]).issubset(set(b))]
    k = len(b)
    ii, jj = np.triu_indices(k)
    A_b = np.zeros((len(rows), len(ii)))
    for ri, r in enumerate(rows):
        w = W1[r, b]
        for idx, (i, j) in enumerate(zip(ii, jj)):
            A_b[ri, idx] = w[i] * w[j] * (1.0 if i == j else 2.0)
    sol, _, _, _ = np.linalg.lstsq(A_b, v1[rows], rcond=None)
    S_b = np.zeros((k, k))
    for idx, (i, j) in enumerate(zip(ii, jj)):
        S_b[i, j] = S_b[j, i] = sol[idx]
    L_b = np.linalg.cholesky(S_b)
    for pi, ci in enumerate(b):
        for pj, cj in enumerate(b):
            L_bd[ci, cj] = L_b[pi, pj]

# Within-block pairs (17 equations for C = F F^T)
within_pairs = []
within_target = []
for b in blocks:
    for pi, ci in enumerate(b):
        for pj in range(pi, len(b)):
            cj = b[pj]
            within_pairs.append((ci, cj))
            within_target.append(1.0 if ci == cj else 0.0)
within_target = np.array(within_target)
n_within = len(within_pairs)

c = be1 / np.abs(g1)
sgn_g1 = np.sign(g1)
mu_h = np.abs(g1) * (c * norm.cdf(c) + norm.pdf(c))
U1 = (sgn_g1 / np.sqrt(v1))[:, None] * W1
U1_w = U1 @ L_bd  # (48, 12)
g_outer = np.outer(np.abs(g1), np.abs(g1))
Eh_outer = np.outer(mu_h, mu_h)

W_BLOCK = 5.0

def residual_and_jac(f_vec):
    F = f_vec.reshape(12, 12)
    C = F @ F.T
    # 17 within-block residuals: C[ci, cj] - delta_{ci, cj}
    res_b = np.empty(n_within)
    for idx, (ci, cj) in enumerate(within_pairs):
        res_b[idx] = W_BLOCK * (C[ci, cj] - within_target[idx])

    # Normalized row vectors V_norm = normalize_rows(U1_w @ F) -> rho = V_norm @ V_norm.T
    V = U1_w @ F  # (48, 12)
    norms = np.linalg.norm(V, axis=1)  # (48,)
    Vn = V / norms[:, None]  # (48, 12)
    rho = Vn @ Vn.T
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)

    M2, Phi2 = relu_second_moment(c[:, None], c[None, :], rho)
    Sigma_h = g_outer * M2 - Eh_outer
    v2_pred = np.einsum('ji,ik,jk->j', W2, Sigma_h, W2)
    res_v2 = (v2_pred - v2) / v2
    return np.concatenate([res_b, res_v2])

def jacobian(f_vec):
    F = f_vec.reshape(12, 12)
    J = np.zeros((n_within + 96, 144))

    # Block constraints Jacobian
    for idx, (ci, cj) in enumerate(within_pairs):
        # d(F[ci,:] . F[cj,:]) / dF
        gF = np.zeros((12, 12))
        gF[ci, :] += F[cj, :]
        gF[cj, :] += F[ci, :]
        J[idx, :] = (W_BLOCK * gF).ravel()

    # v2 constraints Jacobian
    V = U1_w @ F  # (48, 12)
    norms = np.linalg.norm(V, axis=1)  # (48,)
    Vn = V / norms[:, None]  # (48, 12)
    rho = Vn @ Vn.T
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    _, Phi2 = relu_second_moment(c[:, None], c[None, :], rho)
    dSh = g_outer * Phi2  # (48, 48), symmetric

    # For each j=0..95:
    # d(v2_pred[j]) / d(rho[i, k]) = W2[j, i] * W2[j, k] * dSh[i, k] = S_j[i, k] (symmetric)
    # Note diagonal i==k of rho is fixed at 1, wait: since Vn[i] has unit norm, d(Vn[i].Vn[i])/dV = 0 automatically!
    # d(v2_pred[j]) / d(Vn[i, :]) = 2 * sum_k S_j[i, k] * Vn[k, :] = 2 * (S_j @ Vn)[i, :]
    # Let G_Vn[j, i, :] = 2 * (S_j @ Vn)[i, :]  (shape 96, 48, 12)
    # Then d(v2_pred[j]) / d(V[i, :]) = (G_Vn[j, i, :] - (G_Vn[j, i, :] . Vn[i, :]) * Vn[i, :]) / norms[i]
    # Finally d(v2_pred[j]) / dF = U1_w.T @ G_V[j]  (shape 12, 12)
    # Compute G_Vn efficiently:
    # (S_j @ Vn)[i, r] = W2[j, i] * sum_k dSh[i, k] * W2[j, k] * Vn[k, r]
    # Let P[j, k, r] = W2[j, k] * Vn[k, r]  -> (96, 48, 12)
    # Q = einsum('ik,jkr->jir', dSh, P) -> (96, 48, 12)
    # G_Vn = 2 * W2[:, :, None] * Q
    P = W2[:, :, None] * Vn[None, :, :]  # (96, 48, 12)
    Q = np.einsum('ik,jkr->jir', dSh, P)  # (96, 48, 12)
    G_Vn = 2.0 * W2[:, :, None] * Q  # (96, 48, 12)
    dots = np.einsum('jir,ir->ji', G_Vn, Vn)  # (96, 48)
    G_V = (G_Vn - dots[:, :, None] * Vn[None, :, :]) / norms[None, :, None]  # (96, 48, 12)
    G_F = np.einsum('ip,jir->jpr', U1_w, G_V) / v2[:, None, None]  # (96, 12, 12)
    J[n_within:, :] = G_F.reshape(96, 144)
    return J

# Verify Jacobian numerically first!
rng = np.random.default_rng(0)
f_test = (np.eye(12) + 0.1 * rng.standard_normal((12, 12))).ravel()
J_an = jacobian(f_test)
eps = 1e-7
J_fd = np.zeros_like(J_an)
for k in range(144):
    e = np.zeros(144)
    e[k] = eps
    J_fd[:, k] = (residual_and_jac(f_test + e) - residual_and_jac(f_test - e)) / (2 * eps)
print(f"Jacobian verification max abs diff: {np.max(np.abs(J_an - J_fd)):.3e}")

# Solve from several initializations (identity + random)
sols = []
for trial in range(5):
    if trial == 0:
        F0 = np.eye(12)
    else:
        F0 = rng.standard_normal((12, 12)) / np.sqrt(12)
    res_opt = least_squares(residual_and_jac, F0.ravel(), jac=jacobian, method='trf',
                            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=300)
    F_opt = res_opt.x.reshape(12, 12)
    C_opt = F_opt @ F_opt.T
    Sigma_opt = L_bd @ C_opt @ L_bd.T
    Sigma_opt = 0.5 * (Sigma_opt + Sigma_opt.T)
    r_b = res_opt.fun[:n_within] / W_BLOCK
    r_v2 = res_opt.fun[n_within:]
    v1_chk = np.einsum('ij,jk,ik->i', W1, Sigma_opt, W1)
    r_v1 = (v1_chk - v1) / v1
    print(f"Trial {trial}: nfev={res_opt.nfev:3d}, cost={res_opt.cost:.3e}, max|r_block|={np.max(np.abs(r_b)):.3e}, max|r_v1|={np.max(np.abs(r_v1)):.3e}, max|r_v2|={np.max(np.abs(r_v2)):.3e}")
    sols.append(Sigma_opt)

print("\nPairwise Frobenius diffs between recovered Sigma across trials:")
for i in range(len(sols)):
    for j in range(i + 1, len(sols)):
        print(f"  ||S_{i} - S_{j}||_F = {np.linalg.norm(sols[i] - sols[j]):.3e}")

Sigma_best = sols[0]
print("\nEigenvalues of Sigma_best:")
print(np.linalg.eigvalsh(Sigma_best))
C_best = np.linalg.inv(L_bd) @ Sigma_best @ np.linalg.inv(L_bd).T
print("\nEigenvalues of C_best:")
print(np.linalg.eigvalsh(C_best))
np.save("/work/Sigma_best.npy", Sigma_best)
