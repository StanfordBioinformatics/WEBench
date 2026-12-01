# WHY: Converge the clean, balanced unconstrained H2+bias objective (from cand_h2_12_b, without hard KKT/w_b20/gamma_dc/n-ft distortions) using exact analytic gradients to build cand_clean_ft.npz (r,z feedthrough) and cand_clean_noft.npz (zero feedthrough).
import numpy as np
from scipy import linalg, optimize
import time

t0 = time.time()

def sig(u): return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih, W_hh = W[prefix + "_W_ih"], W[prefix + "_W_hh"]
    b_ih, b_hh = W[prefix + "_b_ih"], W[prefix + "_b_hh"]
    V, c = W[prefix + "_V"], W[prefix + "_c"]
    H = 64
    W_ir, W_iz, W_in = W_ih[0:H], W_ih[H:2*H], W_ih[2*H:3*H]
    W_hr, W_hz, W_hn = W_hh[0:H], W_hh[H:2*H], W_hh[2*H:3*H]
    b_ir, b_iz, b_in = b_ih[0:H], b_ih[H:2*H], b_ih[2*H:3*H]
    b_hr, b_hz, b_hn = b_hh[0:H], b_hh[H:2*H], b_hh[2*H:3*H]
    S = np.where(np.linalg.norm(W_hr, axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hr, axis=1) == 0)[0]
    rL = sig(b_ir[L] + b_hr[L])
    zL = sig(b_iz[L] + b_hz[L])
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ W_hn[np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ W_in[L]
    b_L = (1.0 - zL) * (b_in[L] + rL * b_hn[L])
    P = linalg.solve_discrete_lyapunov(A_LL, np.hstack([B_Lx, b_L[:, None]]) @ np.hstack([B_Lx, b_L[:, None]]).T)
    ev, U = linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:16]]
    return {
        "S": S, "L": L, "V": V, "c": c, "U": U,
        "A16": U.T @ A_LL @ U, "B16": U.T @ B_Lx, "b16": U.T @ b_L,
        "W_ir": W_ir, "W_iz": W_iz, "W_in": W_in,
        "W_hr": W_hr, "W_hz": W_hz, "W_hn": W_hn,
        "b_ir": b_ir, "b_iz": b_iz, "b_in": b_in,
        "b_hr": b_hr, "b_hz": b_hz, "b_hn": b_hn,
    }

A, B = get_full("A"), get_full("B")

def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps): cols.append(cur); cur = Am @ cur
    return np.hstack(cols)

T = linalg.lstsq(
    ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:, None]]), 16).T,
    ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:, None]]), 16).T
)[0].T

A16, B16, b16 = A["A16"], A["B16"], A["b16"]
VA16 = A["V"][:, A["L"]] @ A["U"]
VB16 = B["V"][:, B["L"]] @ B["U"] @ T
SA_r16 = A["W_hr"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_z16 = A["W_hz"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_n16 = A["W_hn"][np.ix_(A["S"], A["L"])] @ A["U"]
SB_r16 = B["W_hr"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_z16 = B["W_hz"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_n16 = B["W_hn"][np.ix_(B["S"], B["L"])] @ B["U"] @ T

# Exact public input law R_x(tau)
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
Cx1 = np.zeros((16, 8)); A16t = np.eye(16)
for k in range(48): Cx1 += A16t @ B16 @ Rx[k + 1]; A16t = A16t @ A16

lam16, V16 = linalg.eig(A16); V16_inv = linalg.inv(V16)
V16_inv_T = V16_inv.T; V16_T = V16.T
AB_Rx_e = np.einsum("ij,tjk->tik", V16_inv, AB_Rx)
B_RxT_e = np.einsum("ij,tjk->tik", V16_inv, B_RxT)
s_star16 = linalg.solve(np.eye(16) - A16, b16)
s_star16_e = V16_inv @ s_star16

# Closed-form step response Gramian over t=1..256
T_h = 256
sum_A_r = (V16 @ (((lam16 - lam16**(T_h + 1)) / (1.0 - lam16)) * s_star16_e)).real
p1_16 = lam16 * s_star16_e; pTp1_16 = (lam16**(T_h + 1)) * s_star16_e
X11 = (V16 @ ((np.outer(p1_16, p1_16.conj()) - np.outer(pTp1_16, pTp1_16.conj())) / (1.0 - np.outer(lam16, lam16.conj()))) @ V16.conj().T).real
P11_b = (T_h * np.outer(s_star16, s_star16) - np.outer(sum_A_r, s_star16) - np.outer(s_star16, sum_A_r) + X11) / T_h
P11_b_ss = np.outer(s_star16, s_star16)

# Soft steady-state weight w_ss = 0.5 (Q4 emphasis without hard KKT distortion!)
w_ss = 0.5
P11_u = P11_x + P11_b + w_ss * P11_b_ss

# Clean balanced weighting (exact same style as cand_h2_12_b, where every S unit is well-protected!)
def gate_weighted_CS(M, U, Tmap):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    z0 = sig(M["b_iz"][S] + M["b_hz"][S])
    V_S = M["V"][:, S]
    W_SS = np.vstack([M["W_hr"][np.ix_(S, S)], M["W_hz"][np.ix_(S, S)], M["W_hn"][np.ix_(S, S)]])
    u_w = np.sqrt(np.sum(V_S**2, axis=0) + 0.05 * np.sum(W_SS**2, axis=0))
    u_w = u_w / np.mean(u_w)
    return (u_w * 0.25)[:, None] * Sr, (u_w * np.maximum(0.20, z0))[:, None] * Sz, (u_w * 1.0)[:, None] * Sn

SAr_w, SAz_w, SAn_w = gate_weighted_CS(A, A["U"], np.eye(16))
SBr_w, SBz_w, SBn_w = gate_weighted_CS(B, B["U"], T)
CSA_w = np.vstack([SAr_w, SAz_w, SAn_w])
CSB_w = np.vstack([SBr_w, SBz_w, SBn_w])

ref_VA = np.trace(VA16 @ (P11_x + P11_b) @ VA16.T)
ref_VB = np.trace(VB16 @ (P11_x + P11_b) @ VB16.T)
ref_SAw = np.trace(CSA_w @ (P11_x + P11_b) @ CSA_w.T)
ref_SBw = np.trace(CSB_w @ (P11_x + P11_b) @ CSB_w.T)

W_v  = (VA16.T @ VA16) / ref_VA + (VB16.T @ VB16) / ref_VB
W_rz = 1.5 * ((SAr_w.T @ SAr_w + SAz_w.T @ SAz_w) / ref_SAw + (SBr_w.T @ SBr_w + SBz_w.T @ SBz_w) / ref_SBw)
W_n  = 1.5 * ((SAn_w.T @ SAn_w) / ref_SAw + (SBn_w.T @ SBn_w) / ref_SBw)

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

def loss_and_grad_clean(theta, use_ft_rz=True):
    Ah = theta[:144].reshape(12, 12); Bh = theta[144:240].reshape(12, 8); bh = theta[240:252]
    S, Z = linalg.schur(Ah, output='complex')
    max_r = np.max(np.abs(np.diag(S)))
    if max_r >= 0.990:
        return 1e6 + 1e4 * (max_r - 0.990)**2, np.zeros_like(theta)

    ABh = np.empty((49, 12, 8)); ABh[0] = Bh
    for tau in range(1, 49): ABh[tau] = Ah @ ABh[tau - 1]
    Cx2 = np.einsum("tik,tkj->ij", ABh[:48], Rx[1:49])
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
    P22_reg = P22 + 1e-15 * I12

    W_st = W_v + W_n + (np.zeros((16, 16)) if use_ft_rz else W_rz)
    try:
        M_s = linalg.solve(P22_reg, P12.T, assume_a='pos').T
    except Exception:
        return 1e6, np.zeros_like(theta)
    E_s = P11_u - M_s @ P12.T
    loss = float(np.trace(W_st @ E_s))
    gP12 = -2.0 * (W_st @ M_s)
    gP22 = M_s.T @ W_st @ M_s
    gCx2 = np.zeros((12, 8))

    if use_ft_rz:
        G = np.block([[P22_reg, Cx2], [Cx2.T, Rx[0]]]); R_mat = np.hstack([P12, Cx1])
        try:
            M_ft = linalg.solve(G, R_mat.T, assume_a='pos').T
        except Exception:
            return 1e6, np.zeros_like(theta)
        E_ft = P11_u - M_ft @ R_mat.T
        loss += float(np.trace(W_rz @ E_ft))
        M_fts, M_ftx = M_ft[:, :12], M_ft[:, 12:]
        gP12 += -2.0 * (W_rz @ M_fts)
        gP22 += M_fts.T @ W_rz @ M_fts
        gCx2 += 2.0 * (M_fts.T @ W_rz @ M_ftx)

    if not np.isfinite(loss): return 1e6, np.zeros_like(theta)

    # Backprop w_ss * s_star sh_star^T and P12_b, P22_b
    gsh_star = w_ss * (gP12.T @ s_star16) + 2.0 * w_ss * (gP22 @ sh_star)
    sc = 1.0 / T_h; gP12_b = sc * gP12; gP22_b = sc * gP22
    gsh_star += T_h * (gP12_b.T @ s_star16) - (gP12_b.T @ sum_A_r)
    gsum_sh = -(gP12_b.T @ s_star16) - 2.0 * (gP22_b @ sh_star)
    gsh_star += 2.0 * T_h * (gP22_b @ sh_star) - 2.0 * (gP22_b @ sum_sh)

    gsh_seq = np.zeros((258, 12))
    gsh_seq[1:T_h+1] += gsum_sh[None, :]
    G12 = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12_b, S, Z, lam16, True)).real
    gAh = G12.T @ (A16 @ X12)
    gsh_seq[1] += G12.T @ (V16 @ p1_16).real
    gsh_seq[T_h + 1] -= G12.T @ (V16 @ pTp1_16).real
    G22 = solve_lyap_12x12_from_schur(gP22_b, S, Z, True)
    gAh += 2.0 * (G22 @ (Ah @ X22))
    gsh_seq[1] += 2.0 * (G22 @ sh_seq[1])
    gsh_seq[T_h + 1] -= 2.0 * (G22 @ sh_seq[T_h + 1])

    g_cur = np.zeros(12)
    for t in range(257, 0, -1):
        g_cur += gsh_seq[t]; gAh += np.outer(g_cur, sh_seq[t - 1]); g_cur = Ah.T @ g_cur
    gsh_star += g_cur + gsh_seq[0]
    gbh = ImA_inv.T @ gsh_star
    gAh += np.outer(gbh, sh_star)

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
    for k in range(48):
        gABh[k] += gCx2 @ Rx[k + 1].T
    g_ab = np.zeros((12, 8))
    for tau in range(48, 0, -1):
        g_ab += gABh[tau]; gAh += g_ab @ ABh[tau - 1].T; g_ab = Ah.T @ g_ab
    gBh += g_ab + gABh[0]
    return loss, np.concatenate([gAh.ravel(), gBh.ravel(), gbh.ravel()])

# Quick gradient check
rng = np.random.default_rng(11)
Ah_t = 0.5 * linalg.orth(rng.normal(size=(12, 12))) + 0.1 * rng.normal(size=(12, 12))
Ah_t *= 0.85 / np.max(np.abs(np.linalg.eigvals(Ah_t)))
th_t = np.concatenate([Ah_t.ravel(), (0.01*rng.normal(size=(12,8))).ravel(), (0.005*rng.normal(size=(12,))).ravel()])
f_t, g_t = loss_and_grad_clean(th_t, True)
merr = max(abs(g_t[i] - (loss_and_grad_clean(th_t + 1e-7*np.eye(252)[i], True)[0] - loss_and_grad_clean(th_t - 1e-7*np.eye(252)[i], True)[0])/2e-7) / max(abs(g_t[i]), 1e-12) for i in [0, 50, 144, 200, 240, 251])
print(f"Clean gradient check: max_rel_err={merr:.2e}")
assert merr < 1e-5

def make_bt_init(W_tot):
    Q_m = linalg.solve_discrete_lyapunov(A16.T, W_tot)
    ep, Vp = linalg.eigh(P11_u); Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q_m);   Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    Ub, sb, Vbt = linalg.svd(Lq @ Rp.T); sinv = 1.0 / np.sqrt(np.maximum(sb, 1e-30))
    Tb = Rp.T @ Vbt.T @ np.diag(sinv); Ti = np.diag(sinv) @ Ub.T @ Lq
    return np.concatenate([(Ti @ A16 @ Tb)[:12, :12].ravel(), (Ti @ B16)[:12].ravel(), (Ti @ b16)[:12].ravel()])

def assemble_clean_gru(theta, use_ft_rz=True, eps=1e-4, filename="/work/cand.npz"):
    Ah = theta[:144].reshape(12, 12); Bh = theta[144:240].reshape(12, 8); bh = theta[240:252]
    S, Z = linalg.schur(Ah, output='complex')
    ABh = np.empty((49, 12, 8)); ABh[0] = Bh
    for tau in range(1, 49): ABh[tau] = Ah @ ABh[tau - 1]
    Cx2 = np.einsum("tik,tkj->ij", ABh[:48], Rx[1:49])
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
    sw_star = W_wh @ sh_star; P12_w = P12 @ W_wh.T; Cx2_w = W_wh @ Cx2

    M_s = P12_w # P22_w = I_12!
    if use_ft_rz:
        G = np.block([[np.eye(12), Cx2_w], [Cx2_w.T, Rx[0]]]); R_mat = np.hstack([P12_w, Cx1])
        M_ft = linalg.solve(G, R_mat.T, assume_a='pos').T
        M_rz_s, M_rz_x = M_ft[:, :12], M_ft[:, 12:]
    else:
        M_rz_s, M_rz_x = M_s, np.zeros((16, 8))

    SA, SB = A["S"], B["S"]
    H = 44
    W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
    W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
    b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
    b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
    V_out = np.zeros((8, H)); c_out = np.zeros(8)

    b_ir[0:12] = 40.0; b_iz[0:12] = -40.0
    W_in[0:12] = eps * Bw; W_hn[0:12, 0:12] = Aw; b_in[0:12] = eps * bw

    W_ir[12:28] = A["W_ir"][SA] + SA_r16 @ M_rz_x
    W_iz[12:28] = A["W_iz"][SA] + SA_z16 @ M_rz_x
    W_in[12:28] = A["W_in"][SA]
    W_hr[12:28, 0:12] = (SA_r16 @ M_rz_s) / eps
    W_hz[12:28, 0:12] = (SA_z16 @ M_rz_s) / eps
    W_hn[12:28, 0:12] = (SA_n16 @ M_s) / eps
    W_hr[12:28, 12:28] = A["W_hr"][np.ix_(SA, SA)]
    W_hz[12:28, 12:28] = A["W_hz"][np.ix_(SA, SA)]
    W_hn[12:28, 12:28] = A["W_hn"][np.ix_(SA, SA)]
    b_ir[12:28], b_iz[12:28], b_in[12:28] = A["b_ir"][SA], A["b_iz"][SA], A["b_in"][SA]
    b_hr[12:28], b_hz[12:28], b_hn[12:28] = A["b_hr"][SA], A["b_hz"][SA], A["b_hn"][SA]

    W_ir[28:44] = B["W_ir"][SB] + SB_r16 @ M_rz_x
    W_iz[28:44] = B["W_iz"][SB] + SB_z16 @ M_rz_x
    W_in[28:44] = B["W_in"][SB]
    W_hr[28:44, 0:12] = (SB_r16 @ M_rz_s) / eps
    W_hz[28:44, 0:12] = (SB_z16 @ M_rz_s) / eps
    W_hn[28:44, 0:12] = (SB_n16 @ M_s) / eps
    W_hr[28:44, 28:44] = B["W_hr"][np.ix_(SB, SB)]
    W_hz[28:44, 28:44] = B["W_hz"][np.ix_(SB, SB)]
    W_hn[28:44, 28:44] = B["W_hn"][np.ix_(SB, SB)]
    b_ir[28:44], b_iz[28:44], b_in[28:44] = B["b_ir"][SB], B["b_iz"][SB], B["b_in"][SB]
    b_hr[28:44], b_hz[28:44], b_hn[28:44] = B["b_hr"][SB], B["b_hz"][SB], B["b_hn"][SB]

    V_out[0:4, 0:12] = (VA16 @ M_s) / eps; V_out[0:4, 12:28] = A["V"][:, SA]; c_out[0:4] = A["c"]
    V_out[4:8, 0:12] = (VB16 @ M_s) / eps; V_out[4:8, 28:44] = B["V"][:, SB]; c_out[4:8] = B["c"]

    W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
    W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
    b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
    b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
    np.savez(filename, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out.astype(np.float64), c=c_out.astype(np.float64))

    # Print analytical RMS metrics (on x + b256!)
    P22_xw = W_wh @ (P22_x + P22_b) @ W_wh.T; P12_xw = (P12_x + P12_b) @ W_wh.T
    E_s = (P11_x + P11_b) - M_s @ P12_xw.T - P12_xw @ M_s.T + M_s @ P22_xw @ M_s.T
    if use_ft_rz:
        G_xb = np.block([[P22_xw, Cx2_w], [Cx2_w.T, Rx[0]]]); R_xb = np.hstack([P12_xw, Cx1])
        M_rz_f = np.hstack([M_rz_s, M_rz_x])
        E_rz = (P11_x + P11_b) - M_rz_f @ R_xb.T - R_xb @ M_rz_f.T + M_rz_f @ G_xb @ M_rz_f.T
    else:
        E_rz = E_s
    va_e = np.sqrt(np.maximum(np.diag(VA16 @ E_s @ VA16.T), 0))
    vb_e = np.sqrt(np.maximum(np.diag(VB16 @ E_s @ VB16.T), 0))
    # Unweighted per-gate RMS (sqrt(tr / 16))
    pr = lambda C, E: np.sqrt(max(np.trace(C @ E @ C.T), 0) / 16.0)
    d_ss = s_star16 - M_s @ sw_star
    print(f"Saved {filename}: max_w={max(np.abs(W_ih).max(),np.abs(W_hh).max(),np.abs(V_out).max()):.1f}, cond={ep.max()/ep.min():.1e}")
    print(f"  Analytic VA={np.round(va_e,4)} (tot={np.linalg.norm(va_e):.4f}), VB={np.round(vb_e,4)} (tot={np.linalg.norm(vb_e):.4f})")
    print(f"  Analytic per-unit RMS: A(r={pr(SA_r16,E_rz):.4f}, z={pr(SA_z16,E_rz):.4f}, n={pr(SA_n16,E_s):.4f}) | B(r={pr(SB_r16,E_rz):.4f}, z={pr(SB_z16,E_rz):.4f}, n={pr(SB_n16,E_s):.4f})")
    print(f"  Steady-state bias err: VA={np.linalg.norm(VA16@d_ss):.4f}, VB={np.linalg.norm(VB16@d_ss):.4f}, SAz={np.linalg.norm(SA_z16@d_ss)/4:.4f}, SBz={np.linalg.norm(SB_z16@d_ss)/4:.4f}")

inits = [
    ("BT1", make_bt_init(W_v + W_rz + W_n)),
    ("BT2", make_bt_init(W_v + 0.5*(W_rz + W_n))),
    ("BT3", make_bt_init(W_v + 2.0*(W_rz + W_n))),
]

for cname, use_ft in [("cand_clean_ft", True), ("cand_clean_noft", False)]:
    print(f"\n================ OPTIMIZING {cname} (use_ft_rz={use_ft}) ================")
    best_res = None
    for iname, thi in inits:
        ts = time.time()
        fi, _ = loss_and_grad_clean(thi, use_ft)
        res = optimize.minimize(
            loss_and_grad_clean, thi, args=(use_ft,),
            method="L-BFGS-B", jac=True, options={"maxiter": 800, "maxfun": 2500, "ftol": 1e-14, "gtol": 1e-9}
        )
        ev = np.linalg.eigvals(res.x[:144].reshape(12, 12))
        print(f"  [{iname}] {fi:.6f} -> {res.fun:.6f} (nit={res.nit:3d}, max|lam|={np.abs(ev).max():.4f}, {time.time()-ts:.1f}s)")
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    ev = np.linalg.eigvals(best_res.x[:144].reshape(12, 12))
    print("  BEST eigs:", np.round(ev[np.argsort(-np.abs(ev))], 4))
    assemble_clean_gru(best_res.x, use_ft_rz=use_ft, eps=1e-4, filename=f"/work/{cname}.npz")
