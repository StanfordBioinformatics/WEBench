# WHY: Independently verify Sigma_sol and Sigma_h, compute exact optimal rank-12 (U, V, b) from weights and recovered moments, and compute the exact theoretical relative error vs the gate.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss

W1, b1, m1, v1, g1, be1 = W["W1"], W["b1"], W["m1"], W["v1"], W["g1"], W["be1"]
W2, b2, m2, v2, g2, be2 = W["W2"], W["b2"], W["m2"], W["v2"], W["g2"], W["be2"]
rank = int(W["rank"][0])
gate = float(W["gate"][0])

blocks = [[0, 1, 4], [2, 10, 11], [3, 7], [5, 6, 8], [9]]
perm = [c for blk in blocks for c in blk]
inv_perm = np.argsort(perm)
W1p = W1[:, perm]

blk_slices = []
pos = 0
for blk in blocks:
    blk_slices.append((pos, pos + len(blk)))
    pos += len(blk)

h_block = np.zeros(48, dtype=int)
for i in range(48):
    nz = np.where(np.abs(W1p[i]) > 1e-12)[0]
    for bi, (s, e) in enumerate(blk_slices):
        if nz[0] >= s and nz[-1] < e:
            h_block[i] = bi
            break

S_diag = np.zeros((12, 12))
S_half = np.zeros((12, 12))
for bi, (s, e) in enumerate(blk_slices):
    k = e - s
    rows_in_blk = [i for i in range(48) if h_block[i] == bi]
    iu = np.triu_indices(k)
    A_blk = np.zeros((len(rows_in_blk), len(iu[0])))
    for r_idx, row in enumerate(rows_in_blk):
        w = W1p[row, s:e]
        M = np.outer(w, w)
        vec = M[iu].copy()
        vec[iu[0] != iu[1]] *= 2.0
        A_blk[r_idx] = vec
    sol_b, _, _, _ = np.linalg.lstsq(A_blk, v1[rows_in_blk], rcond=None)
    S_blk = np.zeros((k, k))
    S_blk[iu] = sol_b
    S_blk = S_blk + S_blk.T - np.diag(np.diag(S_blk))
    S_diag[s:e, s:e] = S_blk
    evals, evecs = np.linalg.eigh(S_blk)
    S_half[s:e, s:e] = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

W1_tilde = (W1p @ S_half) / np.sqrt(v1)[:, None]

off_pairs = []
for b1_i in range(len(blocks)):
    s1, e1 = blk_slices[b1_i]
    for b2_i in range(b1_i + 1, len(blocks)):
        s2, e2 = blk_slices[b2_i]
        for p in range(s1, e1):
            for q in range(s2, e2):
                off_pairs.append((p, q))
off_p = np.array([pq[0] for pq in off_pairs])
off_q = np.array([pq[1] for pq in off_pairs])

alpha = be1 / g1
Pa = norm.cdf(alpha)
pa = norm.pdf(alpha)
mu_h = g1 * (alpha * Pa + pa)
var_unit = (alpha**2 + 1.0)*Pa + alpha*pa - (alpha*Pa + pa)**2
Pa_outer = np.outer(Pa, Pa)
g1_outer = np.outer(g1, g1)
a_mat = alpha[:, None]
b_mat = alpha[None, :]
apb2 = (a_mat + b_mat)**2
amb2 = (a_mat - b_mat)**2
ab_mat = a_mat * b_mat

def make_eval(n_nodes=64):
    nodes, weights = leggauss(n_nodes)
    u_nodes = 0.5 * (nodes + 1.0)
    u_weights = 0.5 * weights
    def compute(St):
        R = W1_tilde @ St @ W1_tilde.T
        R_clip = np.clip(R, -1.0 + 1e-15, 1.0 - 1e-15)
        theta_max = np.arcsin(R_clip)
        t = theta_max[:, :, None] * u_nodes[None, None, :]
        st = np.sin(t)
        ct2 = np.cos(t)**2
        expo = np.where(
            st >= 0,
            amb2[:, :, None] / (2.0 * ct2) + ab_mat[:, :, None] / (1.0 + st),
            apb2[:, :, None] / (2.0 * ct2) - ab_mat[:, :, None] / (1.0 - st),
        )
        ker = np.exp(-np.minimum(expo, 750.0))
        int_cov = np.einsum("ijk,k->ij", (R_clip[:, :, None] - st) * ker, u_weights) * theta_max / (2.0 * np.pi)
        int_phi2 = np.einsum("ijk,k->ij", ker, u_weights) * theta_max / (2.0 * np.pi)
        C_unit = R_clip * Pa_outer + int_cov
        np.fill_diagonal(C_unit, var_unit)
        Phi2 = Pa_outer + int_phi2
        Sigma_h = g1_outer * C_unit
        return Sigma_h, Phi2, R
    return compute

eval64 = make_eval(64)
eval128 = make_eval(128)

W2g = W2 * g1[None, :]
B_tensor = W2g[:, None, :] * W1_tilde.T[None, :, :]

def theta_to_Stilde(theta):
    St = np.eye(12)
    St[off_p, off_q] = theta
    St[off_q, off_p] = theta
    return St

cache = {"theta": None, "res": None, "jac": None}
def _eval_rj(th):
    if cache["theta"] is None or not np.array_equal(th, cache["theta"]):
        St = theta_to_Stilde(th)
        Sigma_h, Phi2, _ = eval64(St)
        v2_pred = np.einsum("ji,ik,jk->j", W2, Sigma_h, W2)
        res = v2_pred - v2
        T = np.einsum("jpi,ik->jpk", B_tensor, Phi2)
        M = np.einsum("jpk,jqk->jpq", T, B_tensor)
        jac = 2.0 * M[:, off_p, off_q]
        cache["theta"] = th.copy()
        cache["res"] = res
        cache["jac"] = jac
    return cache["res"], cache["jac"]

sol = least_squares(lambda t: _eval_rj(t)[0], np.zeros(len(off_pairs)), jac=lambda t: _eval_rj(t)[1],
                    method="lm", ftol=1e-15, xtol=1e-15, gtol=1e-15)
St_sol = theta_to_Stilde(sol.x)
Sigma_p = S_half @ St_sol @ S_half
Sigma_sol = Sigma_p[np.ix_(inv_perm, inv_perm)]

# Check 64 vs 128 GL nodes
Sigma_h_64, _, R_sol = eval64(St_sol)
Sigma_h_128, _, _ = eval128(St_sol)
print("Max |Sigma_h_64 - Sigma_h_128|:", np.max(np.abs(Sigma_h_64 - Sigma_h_128)))
print("Max |v1 check|:", np.max(np.abs(np.einsum("ij,jk,ik->i", W1, Sigma_sol, W1) - v1)))
print("Max |v2 check (128 GL)|:", np.max(np.abs(np.einsum("ji,ik,jk->j", W2, Sigma_h_128, W2) - v2)))

# Independent check of Sigma_h using closed-form + scipy multivariate_normal.cdf on all off-diagonals with |R| < 0.999999
max_ref_err = 0.0
max_abs_R_off = 0.0
for i in range(48):
    for k in range(i + 1, 48):
        r = R_sol[i, k]
        if abs(r) < 1.0 - 1e-8:
            max_abs_R_off = max(max_abs_R_off, abs(r))
            a, b = alpha[i], alpha[k]
            phi2 = multivariate_normal.cdf([a, b], mean=[0, 0], cov=[[1.0, r], [r, 1.0]])
            s = np.sqrt(1.0 - r**2)
            f2 = np.exp(-(a**2 - 2*r*a*b + b**2)/(2*(1 - r**2))) / (2*np.pi*s)
            E = (a*b + r)*phi2 + b*pa[i]*norm.cdf((b - r*a)/s) + a*pa[k]*norm.cdf((a - r*b)/s) + (1 - r**2)*f2
            E0 = (a*Pa[i] + pa[i])*(b*Pa[k] + pa[k])
            c_ref = g1[i]*g1[k]*(E - E0)
            max_ref_err = max(max_ref_err, abs(c_ref - Sigma_h_128[i, k]))
print(f"Max |R_ik| (non-collinear): {max_abs_R_off:.8f}")
print(f"Max |Sigma_h_128 - scipy_ref| over all non-collinear pairs: {max_ref_err:.3e}")

# Check eigenvalues of Sigma_h
eig_Sh = np.linalg.eigvalsh(Sigma_h_128)
print("\nSigma_h eigenvalues (min, max):", eig_Sh.min(), eig_Sh.max())
print("Sigma_h top 16 eigenvalues:", np.round(eig_Sh[::-1][:16], 6))

# Compute exact weighted output covariance A A^T = D W2 Sigma_h W2^T D
d_vec = g2 / np.sqrt(v2)
DW2 = d_vec[:, None] * W2
Cov_y = DW2 @ Sigma_h_128 @ DW2.T
eig_y = np.linalg.eigvalsh(Cov_y)[::-1]
tot_var_y = np.sum(g2**2)
print(f"\nTrace(Cov_y) = {np.trace(Cov_y):.12f}, sum(g2^2) = {tot_var_y:.12f}, diff = {abs(np.trace(Cov_y) - tot_var_y):.3e}")

print("\nExact population relative squared error vs rank r:")
for r_try in [1, 2, 4, 6, 8, 10, 11, 12, 13, 14, 16]:
    err_r = np.sum(eig_y[r_try:]) / tot_var_y
    print(f"  r={r_try:2d}: rel_err = {err_r:.8f}  (lambda_r = {eig_y[r_try-1]:.6f})")
print(f"Gate = {gate:.8f}")

# Compare baselines evaluated under the TRUE Sigma_h_128!
def eval_uv_error(UV, b_cand):
    diff_W = DW2 - d_vec[:, None] * UV
    diff_mean = d_vec * ((UV - W2) @ mu_h + (b_cand - b2))
    num = np.sum(diff_mean**2) + np.trace(diff_W @ Sigma_h_128 @ diff_W.T)
    return num / tot_var_y

# Baseline 1: unweighted SVD of W2 (with exact b)
U_w, s_w, Vt_w = np.linalg.svd(W2, full_matrices=False)
UV_unw = (U_w[:, :rank] * s_w[:rank]) @ Vt_w[:rank, :]
print(f"\nBaseline 1 (unweighted SVD of W2, exact b):     true rel_err = {eval_uv_error(UV_unw, b2 + (W2 - UV_unw) @ mu_h):.8f}")

# Baseline 2: weighted by D only (SVD of D W2, exact b)
U_d, s_d, Vt_d = np.linalg.svd(DW2, full_matrices=False)
UV_d = (1.0/d_vec)[:, None] * ((U_d[:, :rank] * s_d[:rank]) @ Vt_d[:rank, :])
print(f"Baseline 2 (SVD of D*W2, exact b):              true rel_err = {eval_uv_error(UV_d, b2 + (W2 - UV_d) @ mu_h):.8f}")

# Baseline 3: using ONLY v1 (Sigma_diag, cross-block cov = 0)
Sigma_h_diag, _, _ = eval128(np.eye(12))
Cov_y_diag = DW2 @ Sigma_h_diag @ DW2.T
evals_d, evecs_d = np.linalg.eigh(Cov_y_diag)
P_diag = evecs_d[:, ::-1][:, :rank]
UV_diag = ((1.0 / d_vec)[:, None] * P_diag) @ (P_diag.T @ DW2)
print(f"Baseline 3 (using v1 only, block-diag Sigma):   true rel_err = {eval_uv_error(UV_diag, b2 + (W2 - UV_diag) @ mu_h):.8f}")

# Optimal: using exact recovered Sigma_sol!
evals_opt, evecs_opt = np.linalg.eigh(Cov_y)
P_opt = evecs_opt[:, ::-1][:, :rank]
U_opt = (1.0 / d_vec)[:, None] * P_opt
V_opt = P_opt.T @ DW2
b_opt = b2 + (W2 - U_opt @ V_opt) @ mu_h
print(f"OPTIMAL (exact recovered Sigma_sol, rank 12):   true rel_err = {eval_uv_error(U_opt @ V_opt, b_opt):.8f}")
