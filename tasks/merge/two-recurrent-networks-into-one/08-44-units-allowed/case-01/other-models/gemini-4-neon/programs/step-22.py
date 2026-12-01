# WHY: Run fully converged multi-start analytic-gradient H2 optimization with exact KKT steady-state constraint, early-transient P_b weighting, and analytic Gauss-Hermite saturation-aware physical weights, then build cand_kkt_rz.npz and cand_kkt_rzn.npz.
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

# Analytic input law autocorrelation R_x(tau)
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

step_256 = make_step_precomp(256)
step_20  = make_step_precomp(20)
w_b256, w_b20 = 1.0, 1.0
P11_tot = P11_x + w_b256 * step_256["P11_b"] + w_b20 * step_20["P11_b"]

# Analytic Gauss-Hermite saturation-aware physical output-squared weights (from weights + Rx[0] + P11_x ONLY!)
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)

def gh_expect(fn, mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    return fn(u) @ gh_p

def physical_S_weights_gh(M, U, Tmap):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    V_S = M["V"][:, S]
    Whr_SS, Whz_SS, Whn_SS = M["W_hr"][np.ix_(S, S)], M["W_hz"][np.ix_(S, S)], M["W_hn"][np.ix_(S, S)]
    Wir_S, Wiz_S, Win_S = M["W_ir"][S], M["W_iz"][S], M["W_in"][S]
    br_S = M["b_ir"][S] + M["b_hr"][S]
    bz_S = M["b_iz"][S] + M["b_hz"][S]
    bn_S = M["b_in"][S]; bhn_S = M["b_hn"][S]

    # Analytic pre-activation means and stds (assuming h_S has rms ~ 0.45, independent)
    mu_r = br_S + Sr @ s_star16
    var_r = np.sum((Wir_S @ Rx[0]) * Wir_S, axis=1) + np.sum((Sr @ P11_x) * Sr, axis=1) + 0.2 * np.sum(Whr_SS**2, axis=1)
    mu_z = bz_S + Sz @ s_star16
    var_z = np.sum((Wiz_S @ Rx[0]) * Wiz_S, axis=1) + np.sum((Sz @ P11_x) * Sz, axis=1) + 0.2 * np.sum(Whz_SS**2, axis=1)
    Er = gh_expect(sig, mu_r, np.sqrt(var_r))
    mu_n = bn_S + Er * (bhn_S + Sn @ s_star16)
    var_n = np.sum((Win_S @ Rx[0]) * Win_S, axis=1) + (Er**2) * (np.sum((Sn @ P11_x) * Sn, axis=1) + 0.2 * np.sum(Whn_SS**2, axis=1))

    # Expected squared derivatives (and steady-state leaky-integrator gain!)
    # dh/du_n ~ (1-z) sech^2(u_n) * r; integrated over 1/(1-z) -> sech^2(u_n) * r!
    # dh/du_z ~ z(1-z) (h - n); integrated over 1/(1-z) -> z * (h - n), rms(h-n) ~ 0.6!
    # dh/du_r ~ (1-z) sech^2(u_n) r(1-r) (W_hn h + b_hn); integrated -> sech^2(u_n) r(1-r) * rms(W_hn h + b_hn)!
    Ez = gh_expect(sig, mu_z, np.sqrt(var_z))
    E_sigp_r2 = gh_expect(lambda u: (sig(u)*(1.0-sig(u)))**2, mu_r, np.sqrt(var_r))
    E_sigp_z2 = gh_expect(lambda u: (sig(u)*(1.0-sig(u)))**2, mu_z, np.sqrt(var_z))
    E_sech4   = gh_expect(lambda u: (1.0 - np.tanh(u)**2)**2, mu_n, np.sqrt(var_n))
    # RMS of (W_hn h + b_hn)
    rms_hn2 = (bhn_S + Sn @ s_star16)**2 + np.sum((Sn @ P11_x) * Sn, axis=1) + 0.2 * np.sum(Whn_SS**2, axis=1)

    # Unit output sensitivity: direct + 1-step recurrent through W_SS
    J1 = 0.25 * np.abs(Whr_SS) + 0.25 * np.abs(Whz_SS) + 0.5 * np.abs(Whn_SS)
    g2 = np.sum(V_S**2, axis=0) + 0.15 * np.sum((np.abs(V_S) @ J1)**2, axis=0)

    # Low-frequency vs high-frequency blend for z: (0.5 * z(1-z) + 0.5 * z)^2? Actually 0.35 * (E_sigp_z2 / (1 - 0.85*Ez)**2)
    # Wait: if z=0.98, 1/(1-0.85*0.98) = 6, z(1-z) = 0.02 -> 0.02*6 = 0.12 (reasonable!); if z=0.5, 0.25*1.7 = 0.43; if z=0.01, 0.01*1 = 0.01!
    wr2 = g2 * E_sech4 * E_sigp_r2 * rms_hn2
    wz2 = g2 * E_sigp_z2 * (0.6 / (1.0 - 0.85 * Ez))**2
    wn2 = g2 * E_sech4 * (Er**2)
    return (Sr.T * wr2) @ Sr, (Sz.T * wz2) @ Sz, (Sn.T * wn2) @ Sn, Er

W_SAr, W_SAz, W_SAn, ErA = physical_S_weights_gh(A, A["U"], np.eye(16))
W_SBr, W_SBz, W_SBn, ErB = physical_S_weights_gh(B, B["U"], T)

print("=== GAUSS-HERMITE PHYSICAL OUTPUT-SQUARED WEIGHT TRACES ===")
for nm, Wm in [("VA", VA16.T@VA16), ("VB", VB16.T@VB16), ("SAr", W_SAr), ("SAz", W_SAz), ("SAn", W_SAn), ("SBr", W_SBr), ("SBz", W_SBz), ("SBn", W_SBn)]:
    print(f"  {nm:4s}: tr(W P11_x)={np.trace(Wm @ P11_x):.4f}, tr(W P11_b)={np.trace(Wm @ step_256['P11_b']):.4f}")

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

def loss_and_grad(theta, W_v, W_rz, W_n, use_ft_rz=True, use_ft_n=False):
    Ah = theta[:144].reshape(12, 12)
    Bh = theta[144:240].reshape(12, 8)
    bh = theta[240:252]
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

    def step_gram_fwd(sp):
        T_h = sp["T"]
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0); p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
        X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(sp["p1"], p1_h) - np.outer(sp["pTp1"], pTp1_h), S, Z, lam16, False)).real
        X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
        return ((T_h * np.outer(s_star16, sh_star) - np.outer(sp["sum_A"], sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h,
                (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h, X12, X22)

    P12_b256, P22_b256, X12_256, X22_256 = step_gram_fwd(step_256)
    P12_b20,  P22_b20,  X12_20,  X22_20  = step_gram_fwd(step_20)
    P12 = P12_x + w_b256 * P12_b256 + w_b20 * P12_b20
    P22 = P22_x + w_b256 * P22_b256 + w_b20 * P22_b20
    P22_reg = P22 + 1e-15 * I12

    W_state = W_v + (0.0 if use_ft_n else W_n) + (0.0 if use_ft_rz else W_rz)
    W_ft    = (W_rz if use_ft_rz else np.zeros((16, 16))) + (W_n if use_ft_n else np.zeros((16, 16)))

    try:
        P22i = linalg.solve(P22_reg, np.column_stack([P12.T, sh_star]), assume_a='pos')
    except Exception:
        return 1e6, np.zeros_like(theta)
    M0 = P22i[:, :16].T; v_s = P22i[:, 16]
    alpha_s = float(sh_star @ v_s)
    if alpha_s <= 1e-18: return 1e6, np.zeros_like(theta)
    delta_s = s_star16 - M0 @ sh_star
    M_s = M0 + np.outer(delta_s, v_s) / alpha_s
    E_s = P11_tot - M0 @ P12.T + np.outer(delta_s, delta_s) / alpha_s
    loss_s = float(np.trace(W_state @ E_s))

    gP12 = -2.0 * (W_state @ M_s)
    gP22 = M_s.T @ W_state @ M_s
    gCx2 = np.zeros((12, 8))
    gsh_star = -(2.0 / alpha_s) * (M_s.T @ (W_state @ delta_s))

    loss_ft = 0.0
    if use_ft_rz or use_ft_n:
        G = np.block([[P22_reg, Cx2], [Cx2.T, Rx[0]]]); R_mat = np.hstack([P12, Cx1])
        c0 = np.concatenate([sh_star, np.zeros(8)])
        try:
            Gi = linalg.solve(G, np.column_stack([R_mat.T, c0]), assume_a='pos')
        except Exception:
            return 1e6, np.zeros_like(theta)
        Mft0 = Gi[:, :16].T; v_ft = Gi[:, 16]
        alpha_ft = float(c0 @ v_ft)
        if alpha_ft <= 1e-18: return 1e6, np.zeros_like(theta)
        delta_ft = s_star16 - Mft0 @ c0
        M_ft = Mft0 + np.outer(delta_ft, v_ft) / alpha_ft
        E_ft = P11_tot - Mft0 @ R_mat.T + np.outer(delta_ft, delta_ft) / alpha_ft
        loss_ft = float(np.trace(W_ft @ E_ft))
        M_fts, M_ftx = M_ft[:, :12], M_ft[:, 12:]
        gP12 += -2.0 * (W_ft @ M_fts)
        gP22 += M_fts.T @ W_ft @ M_fts
        gCx2 += 2.0 * (M_fts.T @ W_ft @ M_ftx)
        gsh_star += -(2.0 / alpha_ft) * (M_fts.T @ (W_ft @ delta_ft))

    loss = loss_s + loss_ft
    if not np.isfinite(loss): return 1e6, np.zeros_like(theta)

    gAh = np.zeros((12, 12)); gBh = np.zeros((12, 8)); gsh_seq = np.zeros((258, 12))
    def step_gram_bwd(sp, w_b, X12, X22):
        nonlocal gAh, gsh_star
        T_h = sp["T"]; sc = w_b / T_h; gP12_b = sc * gP12; gP22_b = sc * gP22
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0)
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

    step_gram_bwd(step_256, w_b256, X12_256, X22_256)
    step_gram_bwd(step_20,  w_b20,  X12_20,  X22_20)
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

def make_bt_init(W_tot, P_use):
    Q_m = linalg.solve_discrete_lyapunov(A16.T, W_tot)
    ep, Vp = linalg.eigh(P_use); Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q_m);   Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    Ub, sb, Vbt = linalg.svd(Lq @ Rp.T); sinv = 1.0 / np.sqrt(np.maximum(sb, 1e-30))
    Tb = Rp.T @ Vbt.T @ np.diag(sinv); Ti = np.diag(sinv) @ Ub.T @ Lq
    return np.concatenate([(Ti @ A16 @ Tb)[:12, :12].ravel(), (Ti @ B16)[:12].ravel(), (Ti @ b16)[:12].ravel()])

def assemble_kkt_gru(theta, use_ft_rz=True, use_ft_n=False, eps=1e-4, filename="/work/cand.npz"):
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
    def sg(sp):
        T_h = sp["T"]; sum_sh = np.sum(sh_seq[1:T_h+1], axis=0); p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
        X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(sp["p1"], p1_h) - np.outer(sp["pTp1"], pTp1_h), S, Z, lam16, False)).real
        X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
        return ((T_h * np.outer(s_star16, sh_star) - np.outer(sp["sum_A"], sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h,
                (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h)
    P12_b256, P22_b256 = sg(step_256); P12_b20, P22_b20 = sg(step_20)
    P12 = P12_x + w_b256 * P12_b256 + w_b20 * P12_b20
    P22 = P22_x + w_b256 * P22_b256 + w_b20 * P22_b20

    ep, Vp = linalg.eigh(P22)
    W_wh = np.diag(1.0 / np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    W_un = Vp @ np.diag(np.sqrt(np.maximum(ep, 1e-30)))
    Aw, Bw, bw = W_wh @ Ah @ W_un, W_wh @ Bh, W_wh @ bh
    sw_star = W_wh @ sh_star; P12_w = P12 @ W_wh.T; Cx2_w = W_wh @ Cx2

    M_s = P12_w + np.outer(s_star16 - P12_w @ sw_star, sw_star) / (sw_star @ sw_star)
    if use_ft_rz or use_ft_n:
        G = np.block([[np.eye(12), Cx2_w], [Cx2_w.T, Rx[0]]]); R_mat = np.hstack([P12_w, Cx1])
        c0 = np.concatenate([sw_star, np.zeros(8)])
        Gi = linalg.solve(G, np.column_stack([R_mat.T, c0]), assume_a='pos')
        Mft0 = Gi[:, :16].T; v_ft = Gi[:, 16]
        M_ft = Mft0 + np.outer(s_star16 - Mft0 @ c0, v_ft) / (c0 @ v_ft)
        M_fts, M_ftx = M_ft[:, :12], M_ft[:, 12:]
    else:
        M_fts, M_ftx = M_s, np.zeros((16, 8))

    M_rz_s, M_rz_x = (M_fts, M_ftx) if use_ft_rz else (M_s, np.zeros((16, 8)))
    M_n_s,  M_n_x  = (M_fts, M_ftx) if use_ft_n  else (M_s, np.zeros((16, 8)))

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
    W_in[12:28] = A["W_in"][SA] + (ErA[:, None] * (SA_n16 @ M_n_x))
    W_hr[12:28, 0:12] = (SA_r16 @ M_rz_s) / eps
    W_hz[12:28, 0:12] = (SA_z16 @ M_rz_s) / eps
    W_hn[12:28, 0:12] = (SA_n16 @ M_n_s) / eps
    W_hr[12:28, 12:28] = A["W_hr"][np.ix_(SA, SA)]
    W_hz[12:28, 12:28] = A["W_hz"][np.ix_(SA, SA)]
    W_hn[12:28, 12:28] = A["W_hn"][np.ix_(SA, SA)]
    b_ir[12:28], b_iz[12:28], b_in[12:28] = A["b_ir"][SA], A["b_iz"][SA], A["b_in"][SA]
    b_hr[12:28], b_hz[12:28], b_hn[12:28] = A["b_hr"][SA], A["b_hz"][SA], A["b_hn"][SA]

    W_ir[28:44] = B["W_ir"][SB] + SB_r16 @ M_rz_x
    W_iz[28:44] = B["W_iz"][SB] + SB_z16 @ M_rz_x
    W_in[28:44] = B["W_in"][SB] + (ErB[:, None] * (SB_n16 @ M_n_x))
    W_hr[28:44, 0:12] = (SB_r16 @ M_rz_s) / eps
    W_hz[28:44, 0:12] = (SB_z16 @ M_rz_s) / eps
    W_hn[28:44, 0:12] = (SB_n16 @ M_n_s) / eps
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

    P22_xw = W_wh @ P22_x @ W_wh.T; P12_xw = P12_x @ W_wh.T
    E_s_x = P11_x - M_s @ P12_xw.T - P12_xw @ M_s.T + M_s @ P22_xw @ M_s.T
    P22_bw = W_wh @ P22_b256 @ W_wh.T; P12_bw = P12_b256 @ W_wh.T
    E_s_b = step_256["P11_b"] - M_s @ P12_bw.T - P12_bw @ M_s.T + M_s @ P22_bw @ M_s.T
    P22_b20w = W_wh @ P22_b20 @ W_wh.T; P12_b20w = P12_b20 @ W_wh.T
    E_s_b20 = step_20["P11_b"] - M_s @ P12_b20w.T - P12_b20w @ M_s.T + M_s @ P22_b20w @ M_s.T

    # Also compute ft residual for rz!
    G_x = np.block([[P22_xw, Cx2_w], [Cx2_w.T, Rx[0]]])
    R_x = np.hstack([P12_xw, Cx1])
    M_rz_full = np.hstack([M_rz_s, M_rz_x])
    E_rz_x = P11_x - M_rz_full @ R_x.T - R_x @ M_rz_full.T + M_rz_full @ G_x @ M_rz_full.T
    E_rz_b = step_256["P11_b"] - M_rz_s @ P12_bw.T - P12_bw @ M_rz_s.T + M_rz_s @ P22_bw @ M_rz_s.T

    va_e = np.sqrt(np.maximum(np.diag(VA16 @ (E_s_x + E_s_b) @ VA16.T), 0.0))
    vb_e = np.sqrt(np.maximum(np.diag(VB16 @ (E_s_x + E_s_b) @ VB16.T), 0.0))
    max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(V_out).max())
    kkt_s = np.linalg.norm(M_s @ sw_star - s_star16)
    kkt_ft = np.linalg.norm(M_fts @ sw_star - s_star16)
    print(f"Saved {filename}: max_w={max_w:.1f}, cond(P22)={ep.max()/ep.min():.1e}, kkt=({kkt_s:.1e},{kkt_ft:.1e})")
    print(f"  Analytic VA[0..3] rms={np.round(va_e, 5)} (tot={np.linalg.norm(va_e):.5f})")
    print(f"  Analytic VB[0..3] rms={np.round(vb_e, 5)} (tot={np.linalg.norm(vb_e):.5f})")
    print(f"  Analytic b20(early) VA={np.sqrt(max(np.trace(VA16@E_s_b20@VA16.T),0)):.5f}, VB={np.sqrt(max(np.trace(VB16@E_s_b20@VB16.T),0)):.5f}")
    print(f"  Analytic S-gate phys RMS: A_rz={np.sqrt(max(np.trace((W_SAr+W_SAz)@(E_rz_x+E_rz_b)),0)):.5f} A_n={np.sqrt(max(np.trace(W_SAn@(E_s_x+E_s_b)),0)):.5f} | "
          f"B_rz={np.sqrt(max(np.trace((W_SBr+W_SBz)@(E_rz_x+E_rz_b)),0)):.5f} B_n={np.sqrt(max(np.trace(W_SBn@(E_s_x+E_s_b)),0)):.5f}")

W_v = VA16.T @ VA16 + VB16.T @ VB16
W_rz = W_SAr + W_SAz + W_SBr + W_SBz
W_n = W_SAn + W_SBn

inits = [
    ("BT_phys", make_bt_init(W_v + W_rz + W_n, P11_tot)),
    ("BT_V3",   make_bt_init(W_v + 0.3*(W_rz + W_n), P11_tot)),
    ("BT_S3",   make_bt_init(W_v + 3.0*(W_rz + W_n), P11_tot)),
    ("BT_x",    make_bt_init(W_v + W_rz + W_n, P11_x + step_256["P11_b"])),
]

for cname, use_ft_n in [("cand_kkt_rz", False), ("cand_kkt_rzn", True)]:
    best_res = None
    print(f"\n================ OPTIMIZING {cname} (use_ft_n={use_ft_n}) ================")
    for iname, th_init in inits:
        ts = time.time()
        f_init, _ = loss_and_grad(th_init, W_v, W_rz, W_n, True, use_ft_n)
        res = optimize.minimize(
            loss_and_grad, th_init, args=(W_v, W_rz, W_n, True, use_ft_n),
            method="L-BFGS-B", jac=True, options={"maxiter": 800, "maxfun": 2500, "ftol": 1e-14, "gtol": 1e-9}
        )
        ev = np.linalg.eigvals(res.x[:144].reshape(12, 12))
        print(f"  [{iname:7s}] {f_init:.6f} -> {res.fun:.6f} (nit={res.nit:3d}, nfev={res.nfev:3d}, max|lam|={np.abs(ev).max():.4f}, {time.time()-ts:.1f}s)")
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    ev = np.linalg.eigvals(best_res.x[:144].reshape(12, 12))
    print("  BEST eigs:", np.round(ev[np.argsort(-np.abs(ev))], 4))
    assemble_kkt_gru(best_res.x, use_ft_rz=True, use_ft_n=use_ft_n, eps=1e-4, filename=f"/work/{cname}.npz")
