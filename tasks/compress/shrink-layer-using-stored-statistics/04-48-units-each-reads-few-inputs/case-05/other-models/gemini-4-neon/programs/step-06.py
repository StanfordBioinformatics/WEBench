# WHY: Solve the exact v2 moment equations for the 61 unknown cross-block entries of Sigma via damped Levenberg-Marquardt in the SPD cone, and verify uniqueness via multi-start.
import numpy as np
from scipy.stats import norm
from scipy.special import owens_t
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

# 1. Recover blocks and diagonal blocks of Sigma from v1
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

Sigma_bd = np.zeros((12, 12))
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
            Sigma_bd[ci, cj] = S_b[pi, pj]
            L_bd[ci, cj] = L_b[pi, pj]

# Precompute whitened U1_w = U1 @ L_bd so rho = U1_w @ C @ U1_w.T where C has identity diagonal blocks!
c = be1 / np.abs(g1)
sgn_g1 = np.sign(g1)
mu_h = np.abs(g1) * (c * norm.cdf(c) + norm.pdf(c))
U1 = (sgn_g1 / np.sqrt(v1))[:, None] * W1
U1_w = U1 @ L_bd
g_outer = np.outer(np.abs(g1), np.abs(g1))
Eh_outer = np.outer(mu_h, mu_h)

cross_pairs = []
for bi in range(len(blocks)):
    for bj in range(bi + 1, len(blocks)):
        for p in blocks[bi]:
            for q in blocks[bj]:
                cross_pairs.append((min(p, q), max(p, q)))
cross_p = np.array([p for p, q in cross_pairs])
cross_q = np.array([q for p, q in cross_pairs])

def vec_to_C(x):
    C = np.eye(12)
    C[cross_p, cross_q] = x
    C[cross_q, cross_p] = x
    return C

# Precompute W2 outer products for faster Jacobian: for each j, M_j = dSh * outer(W2[j], W2[j])
# Even faster: we only need U1_w.T @ (dSh * outer(W2[j], W2[j])) @ U1_w
# Notice (U1_w * W2[j][:, None]).T @ dSh @ (U1_w * W2[j][:, None])!
W2_U1w = W2[:, :, None] * U1_w[None, :, :]  # (96, 48, 12)

def eval_res_and_jac(x, compute_jac=True):
    C = vec_to_C(x)
    rho = U1_w @ C @ U1_w.T
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    M2, Phi2 = relu_second_moment(c[:, None], c[None, :], rho)
    Sigma_h = g_outer * M2 - Eh_outer
    v2_pred = np.einsum('ji,ik,jk->j', W2, Sigma_h, W2)
    res = (v2_pred - v2) / v2  # relative residual for balanced weighting across 200x range of v2!
    if not compute_jac:
        return res
    dSh = g_outer * Phi2
    # G_j = W2_U1w[j].T @ dSh @ W2_U1w[j] for all j=0..95 in one einsum
    G_all = np.einsum('jip,ik,jkq->jpq', W2_U1w, dSh, W2_U1w)
    J = 2.0 * G_all[:, cross_p, cross_q] / v2[:, None]
    return res, J

def solve_lm(x0, max_iter=80, verbose=True):
    x = x0.copy()
    lam = 1e-3
    res, J = eval_res_and_jac(x, True)
    cost = 0.5 * np.dot(res, res)
    if verbose:
        print(f"  iter 0: cost={cost:.6e}, max_rel_err={np.max(np.abs(res)):.3e}, min_eig(C)={np.linalg.eigvalsh(vec_to_C(x))[0]:.6f}")
    for it in range(1, max_iter + 1):
        if np.max(np.abs(res)) < 1e-13:
            break
        JTJ = J.T @ J
        JTr = J.T @ res
        diag = np.maximum(np.diag(JTJ), 1e-12)
        accepted = False
        for _ in range(30):
            try:
                step = -np.linalg.solve(JTJ + lam * np.diag(diag), JTr)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            # Ensure new C is SPD (backtrack step if needed)
            alpha = 1.0
            while alpha > 1e-6:
                x_new = x + alpha * step
                eigs = np.linalg.eigvalsh(vec_to_C(x_new))
                if eigs[0] > 1e-12:
                    break
                alpha *= 0.5
            if alpha <= 1e-6:
                lam *= 10.0
                continue
            res_new = eval_res_and_jac(x_new, False)
            cost_new = 0.5 * np.dot(res_new, res_new)
            if cost_new < cost:
                x = x_new
                cost = cost_new
                res, J = eval_res_and_jac(x, True)
                lam = max(lam * 0.3, 1e-14)
                accepted = True
                break
            else:
                lam *= 5.0
        if verbose and (it <= 10 or it % 5 == 0 or np.max(np.abs(res)) < 1e-13):
            print(f"  iter {it:2d}: cost={cost:.6e}, max_rel_err={np.max(np.abs(res)):.3e}, lam={lam:.2e}, alpha={alpha:.3g}, min_eig(C)={np.linalg.eigvalsh(vec_to_C(x))[0]:.6e}")
        if not accepted:
            break
    return x, res, J

print("=== Solve from C = I (x0 = 0) ===")
x_sol, res_sol, J_sol = solve_lm(np.zeros(len(cross_pairs)), verbose=True)

C_sol = vec_to_C(x_sol)
Sigma_sol = L_bd @ C_sol @ L_bd.T
Sigma_sol = 0.5 * (Sigma_sol + Sigma_sol.T)

print("\n=== Solution diagnostics ===")
print("max rel err on v2:", np.max(np.abs(res_sol)))
v1_check = np.einsum('ij,jk,ik->i', W1, Sigma_sol, W1)
print("max rel err on v1:", np.max(np.abs(v1_check - v1) / v1))
print("Eigenvalues of C_sol:", np.linalg.eigvalsh(C_sol))
print("Eigenvalues of Sigma_sol:", np.linalg.eigvalsh(Sigma_sol))
sv_Jsol = np.linalg.svd(J_sol, compute_uv=False)
print(f"Jacobian at solution: rank={np.sum(sv_Jsol > 1e-10)}/61, max_sv={sv_Jsol[0]:.4g}, min_sv={sv_Jsol[-1]:.4g}, cond={sv_Jsol[0]/sv_Jsol[-1]:.3g}")

# Multi-start uniqueness test from 5 random SPD matrices with identical diagonal blocks
rng = np.random.default_rng(42)
print("\n=== Multi-start uniqueness check ===")
for s_idx in range(5):
    # Generate random SPD matrix, then block-whiten its diagonal blocks to I
    A = rng.standard_normal((12, 14))
    M = A @ A.T + 0.5 * np.eye(12)
    # Whiten each block to identity
    L_M = np.zeros((12, 12))
    for b in blocks:
        Lb = np.linalg.cholesky(M[np.ix_(b, b)])
        Linv = np.linalg.inv(Lb)
        for pi, ci in enumerate(b):
            for pj, cj in enumerate(b):
                L_M[ci, cj] = Linv[pi, pj]
    C0 = L_M @ M @ L_M.T
    x0 = C0[cross_p, cross_q]
    x_ms, res_ms, _ = solve_lm(x0, max_iter=80, verbose=False)
    diff = np.linalg.norm(x_ms - x_sol)
    print(f"  start {s_idx}: max_rel_err={np.max(np.abs(res_ms)):.3e}, ||x_ms - x_sol||={diff:.3e}")

np.save("/work/Sigma_sol.npy", Sigma_sol)
