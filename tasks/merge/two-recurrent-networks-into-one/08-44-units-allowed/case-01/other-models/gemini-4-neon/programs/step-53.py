# WHY: Combine tempered closed-loop J0 per-unit weights with coherent left-eigenvector projections of unstable/marginal J0 modes (|lam|>0.95) in our exact-gradient zero-feedthrough H2 optimizer to get both zero tail on yB[0] and minimal error on yA[1], yB[3], and V outputs (cand_cl_bal1.npz and cand_cl_bal2.npz).
import numpy as np
from scipy import linalg, optimize

def sig(u): return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih, W_hh, b_ih, b_hh, V, c = [W[prefix+k] for k in ["_W_ih","_W_hh","_b_ih","_b_hh","_V","_c"]]
    H = 64
    S = np.where(np.linalg.norm(W_hh[:H], axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hh[:H], axis=1) == 0)[0]
    rL = sig(b_ih[:H][L] + b_hh[:H][L]); zL = sig(b_ih[H:2*H][L] + b_hh[H:2*H][L])
    ALL = np.diag(zL) + np.diag((1-zL)*rL) @ W_hh[2*H:3*H][np.ix_(L, L)]
    BLx = np.diag(1-zL) @ W_ih[2*H:3*H][L]
    bL  = (1-zL) * (b_ih[2*H:3*H][L] + rL * b_hh[2*H:3*H][L])
    P = linalg.solve_discrete_lyapunov(ALL, np.hstack([BLx, bL[:,None]]) @ np.hstack([BLx, bL[:,None]]).T)
    ev, U = linalg.eigh(P); U = U[:, np.argsort(-ev)[:16]]
    return {"S":S,"L":L,"V":V,"c":c,"U":U,"A16":U.T@ALL@U,"B16":U.T@BLx,"b16":U.T@bL,
            "W_ir":W_ih[:H],"W_iz":W_ih[H:2*H],"W_in":W_ih[2*H:3*H],
            "W_hr":W_hh[:H],"W_hz":W_hh[H:2*H],"W_hn":W_hh[2*H:3*H],
            "b_ir":b_ih[:H],"b_iz":b_ih[H:2*H],"b_in":b_ih[2*H:3*H],
            "b_hr":b_hh[:H],"b_hz":b_hh[H:2*H],"b_hn":b_hh[2*H:3*H]}

A, B = get_full("A"), get_full("B")
def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps): cols.append(cur); cur = Am @ cur
    return np.hstack(cols)
T = linalg.lstsq(ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:,None]]), 16).T,
                 ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:,None]]), 16).T)[0].T
A16, B16, b16 = A["A16"], A["B16"], A["b16"]
VA16 = A["V"][:, A["L"]] @ A["U"]; VB16 = B["V"][:, B["L"]] @ B["U"] @ T
SA_r16 = A["W_hr"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_z16 = A["W_hz"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_n16 = A["W_hn"][np.ix_(A["S"], A["L"])] @ A["U"]
SB_r16 = B["W_hr"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_z16 = B["W_hz"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_n16 = B["W_hn"][np.ix_(B["S"], B["L"])] @ B["U"] @ T

var_012 = np.mean((np.arange(-64, 65) / 64.0) ** 2)
L_vals = np.arange(8, 49)
acf_012 = np.array([var_012 * np.mean(np.maximum(L_vals - tau, 0)) / np.mean(L_vals) for tau in range(50)])
a_vals = np.arange(16, 65) / 64.0
var_345 = np.mean([np.mean((np.arange(-int(round(a*64)), int(round(a*64))+1) / 64.0) ** 2) for a in a_vals])
Ea2_67 = np.mean((np.arange(32, 65) / 64.0) ** 2)
p_same_67 = [2.0/25.0, 1.0/25.0, 1.0/75.0]
Cov67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])
Rx = np.zeros((50, 8, 8))
for tau in range(50):
    Rx[tau, 0, 0] = Rx[tau, 1, 1] = Rx[tau, 2, 2] = acf_012[tau]
    if tau == 0: Rx[tau, 3, 3] = Rx[tau, 4, 4] = Rx[tau, 5, 5] = var_345
    if tau < 3: Rx[tau, 6:8, 6:8] = p_same_67[tau] * Cov67

AB_Rx = np.zeros((49, 16, 8)); B_RxT = np.zeros((49, 16, 8)); A16t = np.eye(16)
for tau in range(49):
    AB_Rx[tau] = A16t @ B16 @ Rx[tau]; B_RxT[tau] = B16 @ Rx[tau].T; A16t = A16t @ A16
Q11 = AB_Rx[0] @ B16.T + sum(AB_Rx[t] @ B16.T + B16 @ AB_Rx[t].T for t in range(1, 49))
P11_x = linalg.solve_discrete_lyapunov(A16, Q11)
lam16, V16 = linalg.eig(A16); V16_inv = linalg.inv(V16)
V16_inv_T = V16_inv.T; V16_T = V16.T
AB_Rx_e = np.einsum("ij,tjk->tik", V16_inv, AB_Rx)
B_RxT_e = np.einsum("ij,tjk->tik", V16_inv, B_RxT)
s_star16 = linalg.solve(np.eye(16) - A16, b16)
s_star16_e = V16_inv @ s_star16
T_h = 256
sum_A_r = (V16 @ (((lam16 - lam16**(T_h + 1)) / (1.0 - lam16)) * s_star16_e)).real
p1_16 = lam16 * s_star16_e; pTp1_16 = (lam16**(T_h + 1)) * s_star16_e
X11 = (V16 @ ((np.outer(p1_16, p1_16.conj()) - np.outer(pTp1_16, pTp1_16.conj())) / (1.0 - np.outer(lam16, lam16.conj()))) @ V16.conj().T).real
P11_b = (T_h * np.outer(s_star16, s_star16) - np.outer(sum_A_r, s_star16) - np.outer(s_star16, sum_A_r) + X11) / T_h
P11_b_ss = np.outer(s_star16, s_star16)
P_ref = P11_x + P11_b

def solve_sylv_16x12_from_schur(Q_e, S, Z, lam_vec, transpose_S=False):
    R = Q_e @ Z; Y = np.empty_like(R)
    if not transpose_S:
        Sc = S.conj()
        for j in range(11, -1, -1):
            rhs = R[:, j].copy()
            if j < 11: rhs += lam_vec * (Y[:, j+1:] @ Sc[j, j+1:])
            Y[:, j] = rhs / (1.0 - lam_vec * Sc[j, j])
    else:
        for j in range(12):
            rhs = R[:, j].copy()
            if j > 0: rhs += lam_vec * (Y[:, :j] @ S[:j, j])
            Y[:, j] = rhs / (1.0 - lam_vec * S[j, j])
    return Y @ Z.conj().T

def solve_lyap_12x12_from_schur(Q, S, Z, transpose=False):
    R = Z.conj().T @ Q @ Z; Y = np.zeros((12, 12), dtype=np.complex128); Sc = S.conj()
    if not transpose:
        for i in range(11, -1, -1):
            row_off = (S[i, i+1:] @ Y[i+1:, :]) @ Sc.T if i < 11 else 0.0
            rhs_row = R[i, :] + row_off; sii = S[i, i]
            for j in range(11, -1, -1):
                val = rhs_row[j] + (sii * (Y[i, j+1:] @ Sc[j, j+1:]) if j < 11 else 0.0)
                Y[i, j] = val / (1.0 - sii * Sc[j, j])
    else:
        for i in range(12):
            row_off = (Sc[:i, i] @ Y[:i, :]) @ S if i > 0 else 0.0
            rhs_row = R[i, :] + row_off; sii = Sc[i, i]
            for j in range(12):
                val = rhs_row[j] + (sii * (Y[i, :j] @ S[:j, j]) if j > 0 else 0.0)
                Y[i, j] = val / (1.0 - sii * S[j, j])
    return (Z @ Y @ Z.conj().T).real

# Build tempered closed-loop + coherent unstable-mode weight matrices (100% pure weight-space!)
def build_cl_matrix(M, U, Tmap, rho_cap=0.90, p_exp=0.65, w_coh=0.8):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    r0 = sig(M["b_ir"][S] + M["b_hr"][S])
    z0 = sig(M["b_iz"][S] + M["b_hz"][S])
    Whn = M["W_hn"][np.ix_(S, S)]
    V_S = M["V"][:, S]
    W_SS = np.vstack([M["W_hr"][np.ix_(S, S)], M["W_hz"][np.ix_(S, S)], M["W_hn"][np.ix_(S, S)]])

    # Baseline closed-loop Jacobian J0
    J0 = np.diag(z0) + np.diag((1.0 - z0) * r0) @ Whn
    evJ, vrJ = linalg.eig(J0)
    vlJ = linalg.inv(vrJ)
    sr = np.max(np.abs(evJ))
    scale = min(1.0, rho_cap / max(sr, 1e-12))
    G_cl = V_S @ linalg.inv(np.eye(16) - scale * J0)
    g_cl = np.linalg.norm(G_cl, axis=0)

    # Tempered closed-loop unit weight: blend (g_cl / mean)^p_exp with baseline direct+WSS weight!
    # Notice: DO NOT multiply slow units' n-gate by (1-z0) because steady-state gain cancels (1-z0)!
    u_base = np.sqrt(np.sum(V_S**2, axis=0) + 0.05 * np.sum(W_SS**2, axis=0))
    u_base = u_base / np.mean(u_base)
    u_cl = (g_cl / np.mean(g_cl)) ** p_exp
    u_w = 0.4 * u_base + 0.6 * u_cl
    u_w = u_w / np.mean(u_w)

    C_diag = np.vstack([
        (u_w * 0.30)[:, None] * Sr,
        (u_w * np.maximum(0.30, z0))[:, None] * Sz,
        (u_w * 1.00)[:, None] * Sn,
    ])
    W_diag = C_diag.T @ C_diag
    W_diag = W_diag / np.trace(W_diag @ P_ref)

    # Coherent unstable/marginal mode rows (all modes with |lam| > 0.95)!
    coh_rows = []
    used = np.zeros(16, dtype=bool)
    for i in range(16):
        if used[i] or abs(evJ[i]) <= 0.95:
            continue
        lv = vlJ[i]
        # Scale by |V_S @ vrJ[:, i]| (output observability of this unstable mode!)
        obs = np.linalg.norm(V_S @ vrJ[:, i])
        # Extract real (and imag if complex pair) left-eigenvector projections
        vecs = [lv.real]
        if abs(evJ[i].imag) > 1e-8:
            j = np.argmin([abs(evJ[k] - evJ[i].conj()) if k != i else 1e9 for k in range(16)])
            used[j] = True
            vecs.append(lv.imag)
        used[i] = True
        for v in vecs:
            v = v / np.linalg.norm(v)
            # Instantaneous kick into this unstable mode:
            # dn_kick = (1-z0)*r0*du_n, dz_kick = z0*(1-z0)*du_z, dr_kick = (1-z0)*r0*(1-r0)*du_r
            # Note: since all units in the same mode share the same eigenvalue, (1-z0) weighting inside v is EXACT!
            coh_rows.append(obs * (v * (1.0 - z0) * r0) @ Sn)
            coh_rows.append(obs * (v * z0 * (1.0 - z0) * 1.5) @ Sz)
            coh_rows.append(obs * (v * (1.0 - z0) * r0 * (1.0 - r0) * 1.5) @ Sr)
    C_coh = np.vstack(coh_rows)
    W_coh = C_coh.T @ C_coh
    W_coh = W_coh / np.trace(W_coh @ P_ref)
    return W_diag + w_coh * W_coh, C_coh, u_w

# Inspect the unstable mode coherent matrices and tempered unit weights!
_, C_cohA, uwA = build_cl_matrix(A, A["U"], np.eye(16), 0.90, 0.65, 0.8)
_, C_cohB, uwB = build_cl_matrix(B, B["U"], T, 0.90, 0.65, 0.8)
print("Tempered u_w A:", np.round(uwA, 2))
print("Tempered u_w B:", np.round(uwB, 2))
print(f"Coherent unstable rows: A={C_cohA.shape[0]}, B={C_cohB.shape[0]}")

ref_VA = np.trace(VA16 @ P_ref @ VA16.T); ref_VB = np.trace(VB16 @ P_ref @ VB16.T)

def opt_and_eval(W_tot, w_ss, label, filename=None, eps=1e-4):
    P11_u = P11_x + P11_b + w_ss * P11_b_ss
    def fg(theta):
        Ah = theta[:144].reshape(12, 12); Bh = theta[144:240].reshape(12, 8); bh = theta[240:252]
        S, Z = linalg.schur(Ah, output='complex')
        max_r = np.max(np.abs(np.diag(S)))
        if max_r >= 0.990: return 1e6 + 1e4*(max_r - 0.990)**2, np.zeros_like(theta)
        ABh = np.empty((49, 12, 8)); ABh[0] = Bh
        for tau in range(1, 49): ABh[tau] = Ah @ ABh[tau - 1]
        ABh_Rx = np.einsum("tik,tkj->tij", ABh, Rx[:49])
        T22 = np.einsum("tik,jk->ij", ABh_Rx[1:], Bh)
        Q22 = ABh_Rx[0] @ Bh.T + T22 + T22.T
        Q12_e = AB_Rx_e[0] @ Bh.T + np.einsum("tik,jk->ij", AB_Rx_e[1:], Bh) + np.einsum("tik,tjk->ij", B_RxT_e[1:], ABh[1:])
        P12_x = (V16 @ solve_sylv_16x12_from_schur(Q12_e, S, Z, lam16, False)).real
        P22_x = solve_lyap_12x12_from_schur(Q22, S, Z, False)
        I12 = np.eye(12); ImA_inv = linalg.inv(I12 - Ah); sh_star = ImA_inv @ bh
        sh_seq = np.empty((258, 12)); sh_seq[0] = sh_star
        for t in range(1, 258): sh_seq[t] = Ah @ sh_seq[t - 1]
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0); p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
        X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(p1_16, p1_h) - np.outer(pTp1_16, pTp1_h), S, Z, lam16, False)).real
        X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
        P12_b = (T_h * np.outer(s_star16, sh_star) - np.outer(sum_A_r, sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h
        P22_b = (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h
        P12 = P12_x + P12_b + w_ss * np.outer(s_star16, sh_star)
        P22 = P22_x + P22_b + w_ss * np.outer(sh_star, sh_star)
        try: M_s = linalg.solve(P22 + 1e-15 * I12, P12.T, assume_a='pos').T
        except Exception: return 1e6, np.zeros_like(theta)
        loss = float(np.trace(W_tot @ (P11_u - M_s @ P12.T)))
        if not np.isfinite(loss): return 1e6, np.zeros_like(theta)
        gP12 = -2.0 * (W_tot @ M_s); gP22 = M_s.T @ W_tot @ M_s
        gsh_star = w_ss * (gP12.T @ s_star16) + 2.0 * w_ss * (gP22 @ sh_star)
        sc = 1.0 / T_h; gP12_b = sc * gP12; gP22_b = sc * gP22
        gsh_star += T_h * (gP12_b.T @ s_star16) - (gP12_b.T @ sum_A_r)
        gsum_sh = -(gP12_b.T @ s_star16) - 2.0 * (gP22_b @ sh_star)
        gsh_star += 2.0 * T_h * (gP22_b @ sh_star) - 2.0 * (gP22_b @ sum_sh)
        gsh_seq = np.zeros((258, 12)); gsh_seq[1:T_h+1] += gsum_sh[None, :]
        G12 = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12_b, S, Z, lam16, True)).real
        gAh = G12.T @ (A16 @ X12)
        gsh_seq[1] += G12.T @ (V16 @ p1_16).real; gsh_seq[T_h + 1] -= G12.T @ (V16 @ pTp1_16).real
        G22 = solve_lyap_12x12_from_schur(gP22_b, S, Z, True)
        gAh += 2.0 * (G22 @ (Ah @ X22))
        gsh_seq[1] += 2.0 * (G22 @ sh_seq[1]); gsh_seq[T_h + 1] -= 2.0 * (G22 @ sh_seq[T_h + 1])
        g_cur = np.zeros(12)
        for t in range(257, 0, -1):
            g_cur += gsh_seq[t]; gAh += np.outer(g_cur, sh_seq[t - 1]); g_cur = Ah.T @ g_cur
        gsh_star += g_cur + gsh_seq[0]
        gbh = ImA_inv.T @ gsh_star; gAh += np.outer(gbh, sh_star)
        G12_x = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12, S, Z, lam16, True)).real
        gAh += G12_x.T @ (A16 @ P12_x)
        G22_x = solve_lyap_12x12_from_schur(gP22, S, Z, True)
        gAh += 2.0 * (G22_x @ (Ah @ P22_x))
        gABh = np.zeros((49, 12, 8))
        gBh = G12_x.T @ np.sum(AB_Rx, axis=0)
        gABh[1:] += np.einsum("ji,tjk->tik", G12_x, B_RxT[1:])
        gBh += 2.0 * (G22_x @ Bh @ Rx[0])
        for tau in range(1, 49):
            gABh[tau] += 2.0 * (G22_x @ Bh @ Rx[tau].T)
            gBh += 2.0 * (G22_x @ ABh[tau] @ Rx[tau])
        g_ab = np.zeros((12, 8))
        for tau in range(48, 0, -1):
            g_ab += gABh[tau]; gAh += g_ab @ ABh[tau - 1].T; g_ab = Ah.T @ g_ab
        gBh += g_ab + gABh[0]
        return loss, np.concatenate([gAh.ravel(), gBh.ravel(), gbh.ravel()])

    Q_m = linalg.solve_discrete_lyapunov(A16.T, W_tot)
    ep, Vp = linalg.eigh(P11_u); Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q_m);   Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    Ub, sb, Vbt = linalg.svd(Lq @ Rp.T); sinv = 1.0 / np.sqrt(np.maximum(sb, 1e-30))
    Tb = Rp.T @ Vbt.T @ np.diag(sinv); Ti = np.diag(sinv) @ Ub.T @ Lq
    th0 = np.concatenate([(Ti @ A16 @ Tb)[:12, :12].ravel(), (Ti @ B16)[:12].ravel(), (Ti @ b16)[:12].ravel()])
    res = optimize.minimize(fg, th0, method="L-BFGS-B", jac=True, options={"maxiter": 900, "maxfun": 2500, "ftol": 1e-14, "gtol": 1e-9})
    theta = res.x

    Ah = theta[:144].reshape(12, 12); Bh = theta[144:240].reshape(12, 8); bh = theta[240:252]
    S, Z = linalg.schur(Ah, output='complex')
    ABh = np.empty((49, 12, 8)); ABh[0] = Bh
    for tau in range(1, 49): ABh[tau] = Ah @ ABh[tau - 1]
    ABh_Rx = np.einsum("tik,tkj->tij", ABh, Rx[:49])
    T22 = np.einsum("tik,jk->ij", ABh_Rx[1:], Bh)
    Q22 = ABh_Rx[0] @ Bh.T + T22 + T22.T
    Q12_e = AB_Rx_e[0] @ Bh.T + np.einsum("tik,jk->ij", AB_Rx_e[1:], Bh) + np.einsum("tik,tjk->ij", B_RxT_e[1:], ABh[1:])
    P12_x = (V16 @ solve_sylv_16x12_from_schur(Q12_e, S, Z, lam16, False)).real
    P22_x = solve_lyap_12x12_from_schur(Q22, S, Z, False)
    sh_star = linalg.solve(np.eye(12) - Ah, bh)
    sh_seq = np.empty((258, 12)); sh_seq[0] = sh_star
    for t in range(1, 258): sh_seq[t] = Ah @ sh_seq[t - 1]
    sum_sh = np.sum(sh_seq[1:T_h+1], axis=0); p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
    X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(p1_16, p1_h) - np.outer(pTp1_16, pTp1_h), S, Z, lam16, False)).real
    X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
    P12_b = (T_h * np.outer(s_star16, sh_star) - np.outer(sum_A_r, sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h
    P22_b = (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h
    P12 = P12_x + P12_b + w_ss * np.outer(s_star16, sh_star)
    P22 = P22_x + P22_b + w_ss * np.outer(sh_star, sh_star)
    ep, Vp = linalg.eigh(P22)
    W_wh = np.diag(1.0 / np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    W_un = Vp @ np.diag(np.sqrt(np.maximum(ep, 1e-30)))
    Aw, Bw, bw = W_wh @ Ah @ W_un, W_wh @ Bh, W_wh @ bh
    M_s = P12 @ W_wh.T
    P22_xb = W_wh @ (P22_x + P22_b) @ W_wh.T; P12_xb = (P12_x + P12_b) @ W_wh.T
    E_s = (P11_x + P11_b) - M_s @ P12_xb.T - P12_xb @ M_s.T + M_s @ P22_xb @ M_s.T
    va_e = np.sqrt(np.maximum(np.diag(VA16 @ E_s @ VA16.T), 0))
    vb_e = np.sqrt(np.maximum(np.diag(VB16 @ E_s @ VB16.T), 0))
    pr = lambda C: np.sqrt(max(np.trace(C @ E_s @ C.T), 0) / C.shape[0])
    cohA_e = np.sqrt(max(np.trace(C_cohA @ E_s @ C_cohA.T), 0))
    cohB_e = np.sqrt(max(np.trace(C_cohB @ E_s @ C_cohB.T), 0))
    By0 = [1, 3, 11, 13]; Ay1 = [8, 12, 15]
    print(f"  {label:16s} | VA({np.linalg.norm(va_e):.4f}) VB({np.linalg.norm(vb_e):.4f}) | "
          f"A(z={pr(SA_z16):.4f},n={pr(SA_n16):.4f}) B(z={pr(SB_z16):.4f},n={pr(SB_n16):.4f}) | "
          f"By0(z={pr(SB_z16[By0]):.4f},n={pr(SB_n16[By0]):.4f}) cohA={cohA_e:.4f} cohB={cohB_e:.4f}")
    if filename:
        SA, SB = A["S"], B["S"]
        H = 44
        W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
        W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
        b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
        b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
        V_out = np.zeros((8, H)); c_out = np.zeros(8)
        b_ir[0:12] = 40.0; b_iz[0:12] = -40.0
        W_in[0:12] = eps * Bw; W_hn[0:12, 0:12] = Aw; b_in[0:12] = eps * bw
        W_ir[12:28], W_iz[12:28], W_in[12:28] = A["W_ir"][SA], A["W_iz"][SA], A["W_in"][SA]
        W_hr[12:28, 0:12], W_hz[12:28, 0:12], W_hn[12:28, 0:12] = (SA_r16 @ M_s)/eps, (SA_z16 @ M_s)/eps, (SA_n16 @ M_s)/eps
        W_hr[12:28, 12:28], W_hz[12:28, 12:28], W_hn[12:28, 12:28] = A["W_hr"][np.ix_(SA,SA)], A["W_hz"][np.ix_(SA,SA)], A["W_hn"][np.ix_(SA,SA)]
        b_ir[12:28], b_iz[12:28], b_in[12:28] = A["b_ir"][SA], A["b_iz"][SA], A["b_in"][SA]
        b_hr[12:28], b_hz[12:28], b_hn[12:28] = A["b_hr"][SA], A["b_hz"][SA], A["b_hn"][SA]
        W_ir[28:44], W_iz[28:44], W_in[28:44] = B["W_ir"][SB], B["W_iz"][SB], B["W_in"][SB]
        W_hr[28:44, 0:12], W_hz[28:44, 0:12], W_hn[28:44, 0:12] = (SB_r16 @ M_s)/eps, (SB_z16 @ M_s)/eps, (SB_n16 @ M_s)/eps
        W_hr[28:44, 28:44], W_hz[28:44, 28:44], W_hn[28:44, 28:44] = B["W_hr"][np.ix_(SB,SB)], B["W_hz"][np.ix_(SB,SB)], B["W_hn"][np.ix_(SB,SB)]
        b_ir[28:44], b_iz[28:44], b_in[28:44] = B["b_ir"][SB], B["b_iz"][SB], B["b_in"][SB]
        b_hr[28:44], b_hz[28:44], b_hn[28:44] = B["b_hr"][SB], B["b_hz"][SB], B["b_hn"][SB]
        V_out[0:4, 0:12] = (VA16 @ M_s)/eps; V_out[0:4, 12:28] = A["V"][:, SA]; c_out[0:4] = A["c"]
        V_out[4:8, 0:12] = (VB16 @ M_s)/eps; V_out[4:8, 28:44] = B["V"][:, SB]; c_out[4:8] = B["c"]
        np.savez(filename, W_ih=np.vstack([W_ir,W_iz,W_in]), W_hh=np.vstack([W_hr,W_hz,W_hn]),
                 b_ih=np.concatenate([b_ir,b_iz,b_in]), b_hh=np.concatenate([b_hr,b_hz,b_hn]), V=V_out, c=c_out)
        print(f"    -> Saved {filename} (max_w={max(np.abs(W_hr).max(),np.abs(W_hz).max(),np.abs(W_hn).max(),np.abs(V_out).max()):.1f}, cond={ep.max()/ep.min():.1e})")
    return theta

print("\n=== SWEEP BALANCED CLOSED-LOOP + COHERENT UNSTABLE-MODE MODELS ===")
Wv_base = (VA16.T@VA16)/ref_VA + (VB16.T@VB16)/ref_VB
for label, wV, rho, pexp, wcoh, wA, wB, fn in [
    ("bal_coh0.5", 1.0, 0.90, 0.65, 0.5, 1.5, 1.5, None),
    ("bal_coh1.0", 0.9, 0.90, 0.65, 1.0, 1.5, 1.8, "/work/cand_cl_bal1.npz"),
    ("bal_coh2.0", 0.8, 0.92, 0.70, 2.0, 1.5, 2.0, "/work/cand_cl_bal2.npz"),
    ("bal_coh3.0", 0.8, 0.92, 0.75, 3.0, 1.5, 2.0, None),
]:
    WA, _, _ = build_cl_matrix(A, A["U"], np.eye(16), rho, pexp, wcoh)
    WB, _, _ = build_cl_matrix(B, B["U"], T, rho, pexp, wcoh)
    opt_and_eval(wV * Wv_base + wA * WA + wB * WB, 0.5, label, filename=fn)
