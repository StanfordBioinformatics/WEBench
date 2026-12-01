# WHY: Pinpoint the source of the 7.65e-4 gradient discrepancy across Ah, Bh, bh and individual loss components (P_x, P_b, state, ft) to ensure the analytic gradient is exact before running L-BFGS-B.
import numpy as np
from scipy import linalg

def sig(u): return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih, W_hh = W[prefix + "_W_ih"], W[prefix + "_W_hh"]
    b_ih, b_hh = W[prefix + "_b_ih"], W[prefix + "_b_hh"]
    V, c = W[prefix + "_V"], W[prefix + "_c"]
    H = 64
    S = np.where(np.linalg.norm(W_hh[:H], axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hh[:H], axis=1) == 0)[0]
    rL = sig(b_ih[:H][L] + b_hh[:H][L])
    zL = sig(b_ih[H:2*H][L] + b_hh[H:2*H][L])
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ W_hh[2*H:3*H][np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ W_ih[2*H:3*H][L]
    b_L = (1.0 - zL) * (b_ih[2*H:3*H][L] + rL * b_hh[2*H:3*H][L])
    P = linalg.solve_discrete_lyapunov(A_LL, np.hstack([B_Lx, b_L[:, None]]) @ np.hstack([B_Lx, b_L[:, None]]).T)
    ev, U = linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:16]]
    return {"S": S, "L": L, "V": V, "U": U, "A16": U.T@A_LL@U, "B16": U.T@B_Lx, "b16": U.T@b_L,
            "W_hr": W_hh[:H], "W_hz": W_hh[H:2*H], "W_hn": W_hh[2*H:3*H],
            "b_ir": b_ih[:H], "b_iz": b_ih[H:2*H], "b_hr": b_hh[:H], "b_hz": b_hh[H:2*H]}

A, B = get_full("A"), get_full("B")
def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps): cols.append(cur); cur = Am @ cur
    return np.hstack(cols)
T = linalg.lstsq(ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:, None]]), 16).T,
                 ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:, None]]), 16).T)[0].T
A16, B16, b16 = A["A16"], A["B16"], A["b16"]
VA16 = A["V"][:, A["L"]] @ A["U"]
VB16 = B["V"][:, B["L"]] @ B["U"] @ T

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

def make_step_precomp(T_h):
    sum_A_r = (V16 @ (((lam16 - lam16**(T_h + 1)) / (1.0 - lam16)) * s_star16_e)).real
    p1 = lam16 * s_star16_e; pTp1 = (lam16**(T_h + 1)) * s_star16_e
    X11 = (V16 @ ((np.outer(p1, p1.conj()) - np.outer(pTp1, pTp1.conj())) / (1.0 - np.outer(lam16, lam16.conj()))) @ V16.conj().T).real
    P11_b_T = (T_h * np.outer(s_star16, s_star16) - np.outer(sum_A_r, s_star16) - np.outer(s_star16, sum_A_r) + X11) / T_h
    return {"T": T_h, "sum_A": sum_A_r, "p1": p1, "pTp1": pTp1, "P11_b": P11_b_T}
step_256, step_20 = make_step_precomp(256), make_step_precomp(20)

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

# Quick random stable test point!
rng = np.random.default_rng(42)
Ah0 = 0.5 * linalg.orth(rng.normal(size=(12, 12))) + 0.1 * rng.normal(size=(12, 12))
Ah0 *= 0.85 / np.max(np.abs(np.linalg.eigvals(Ah0)))
Bh0 = 0.01 * rng.normal(size=(12, 8))
bh0 = 0.005 * rng.normal(size=(12,))
th0 = np.concatenate([Ah0.ravel(), Bh0.ravel(), bh0.ravel()])

# Verify Schur solvers first!
S, Z = linalg.schur(Ah0, output='complex')
Qr = rng.normal(size=(16, 12))
X1 = (V16 @ solve_sylv_16x12_from_schur(V16_inv @ Qr, S, Z, lam16, False)).real
print("Sylv fwd err:", np.linalg.norm(X1 - A16 @ X1 @ Ah0.T - Qr))
G1 = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ Qr, S, Z, lam16, True)).real
print("Sylv adj err:", np.linalg.norm(G1 - A16.T @ G1 @ Ah0 - Qr))
Q2 = rng.normal(size=(12, 12)); Q2 = Q2 + Q2.T
L1 = solve_lyap_12x12_from_schur(Q2, S, Z, False)
print("Lyap fwd err:", np.linalg.norm(L1 - Ah0 @ L1 @ Ah0.T - Q2))
L2 = solve_lyap_12x12_from_schur(Q2, S, Z, True)
print("Lyap adj err:", np.linalg.norm(L2 - Ah0.T @ L2 @ Ah0 - Q2))

# Test gradient on 4 isolated modes: (x_only, state), (x_only, ft), (x+b, state), (x+b, ft)!
W1 = VA16.T @ VA16 + VB16.T @ VB16

def test_grad(w_b, use_ft, use_kkt):
    def fg(th):
        Ah = th[:144].reshape(12, 12); Bh = th[144:240].reshape(12, 8); bh = th[240:252]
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
        I12 = np.eye(12); ImA_inv = linalg.inv(I12 - Ah); sh_star = ImA_inv @ bh
        sh_seq = np.empty((258, 12)); sh_seq[0] = sh_star
        for t in range(1, 258): sh_seq[t] = Ah @ sh_seq[t - 1]
        sp = step_256; T_h = sp["T"]
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0); p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
        X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(sp["p1"], p1_h) - np.outer(sp["pTp1"], pTp1_h), S, Z, lam16, False)).real
        X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
        P12_b = (T_h * np.outer(s_star16, sh_star) - np.outer(sp["sum_A"], sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h
        P22_b = (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h
        P11_u = P11_x + w_b * sp["P11_b"]
        P12 = P12_x + w_b * P12_b
        P22 = P22_x + w_b * P22_b
        gCx2 = np.zeros((12, 8)); gsh_star = np.zeros(12)
        if not use_ft:
            P22i = linalg.solve(P22, np.column_stack([P12.T, sh_star]), assume_a='pos')
            M0 = P22i[:, :16].T; v_s = P22i[:, 16]
            if use_kkt:
                alpha_s = float(sh_star @ v_s); delta_s = s_star16 - M0 @ sh_star
                M = M0 + np.outer(delta_s, v_s) / alpha_s
                E = P11_u - M0 @ P12.T + np.outer(delta_s, delta_s) / alpha_s
                gsh_star += -(2.0 / alpha_s) * (M.T @ (W1 @ delta_s))
            else:
                M = M0; E = P11_u - M0 @ P12.T
            loss = float(np.trace(W1 @ E))
            gP12 = -2.0 * (W1 @ M); gP22 = M.T @ W1 @ M
        else:
            G = np.block([[P22, Cx2], [Cx2.T, Rx[0]]]); R_mat = np.hstack([P12, Cx1])
            c0 = np.concatenate([sh_star, np.zeros(8)])
            Gi = linalg.solve(G, np.column_stack([R_mat.T, c0]), assume_a='pos')
            M0 = Gi[:, :16].T; v_ft = Gi[:, 16]
            if use_kkt:
                alpha_ft = float(c0 @ v_ft); delta_ft = s_star16 - M0 @ c0
                M = M0 + np.outer(delta_ft, v_ft) / alpha_ft
                E = P11_u - M0 @ R_mat.T + np.outer(delta_ft, delta_ft) / alpha_ft
                gsh_star += -(2.0 / alpha_ft) * (M[:, :12].T @ (W1 @ delta_ft))
            else:
                M = M0; E = P11_u - M0 @ R_mat.T
            loss = float(np.trace(W1 @ E))
            Ms, Mx = M[:, :12], M[:, 12:]
            gP12 = -2.0 * (W1 @ Ms); gP22 = Ms.T @ W1 @ Ms; gCx2 = 2.0 * (Ms.T @ W1 @ Mx)
        gAh = np.zeros((12, 12)); gBh = np.zeros((12, 8)); gsh_seq = np.zeros((258, 12))
        if w_b > 0:
            sc = w_b / T_h; gP12_b = sc * gP12; gP22_b = sc * gP22
            gsh_star += T_h * (gP12_b.T @ s_star16) - (gP12_b.T @ sp["sum_A"])
            gsum_sh = -(gP12_b.T @ s_star16)
            gsh_star += 2.0 * T_h * (gP22_b @ sh_star) - 2.0 * (gP22_b @ sum_sh)
            gsum_sh += -2.0 * (gP22_b @ sh_star)
            gsh_seq[1:T_h+1] += gsum_sh[None, :]
            G12 = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12_b, S, Z, lam16, True)).real
            gAh += G12.T @ (A16 @ X12)
            gsh_seq[1] += G12.T @ (V16 @ sp["p1"]).real
            gsh_seq[T_h + 1] -= G12.T @ (V16 @ sp["pTp1"]).real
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
        gBh += G12_x.T @ np.sum(AB_Rx, axis=0)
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

    f, g = fg(th0)
    # Check Ah, Bh, bh separately!
    eps = 1e-7
    for name, sl in [("Ah", slice(0, 144)), ("Bh", slice(144, 240)), ("bh", slice(240, 252))]:
        idxs = range(sl.start, min(sl.stop, sl.start + 6))
        merr = 0.0
        for idx in idxs:
            tp = th0.copy(); tp[idx] += eps
            tm = th0.copy(); tm[idx] -= eps
            g_fd = (fg(tp)[0] - fg(tm)[0]) / (2 * eps)
            merr = max(merr, abs(g[idx] - g_fd) / max(abs(g[idx]), abs(g_fd), 1e-12))
        print(f"  w_b={w_b} ft={int(use_ft)} kkt={int(use_kkt)} {name}: max_rel_err={merr:.2e}")

for w_b in [0.0, 1.0]:
    for use_ft in [False, True]:
        for use_kkt in [False, True]:
            test_grad(w_b, use_ft, use_kkt)
