# WHY: Evaluate cand_v2_noft and cand_v3_noft from pass_7.npz against pass_1.npz, and run a multi-basin pure weight-space check on whether retaining both 0.954 poles reaches a strictly lower H2 objective and lower VA[1].
import numpy as np
from scipy import linalg, optimize

p1 = np.load("/work/pass_1.npz")
p7 = np.load("/work/pass_7.npz")
yA, yB = p1["A__outputs"], p1["B__outputs"]

def grading_metric(yhat, y):
    ybar = y.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((yhat - y)**2, axis=(1, 2))
    den_i = np.sum((y - ybar)**2, axis=(1, 2))
    N = len(num_i)
    r = np.sum(num_i) / np.sum(den_i)
    Vbar = np.mean(den_i)
    cov = np.cov(num_i, den_i, ddof=1)
    var_r = (cov[0,0] - 2*r*cov[0,1] + (r**2)*cov[1,1]) / (N * Vbar**2)
    r_hi = r + 1.959964 * np.sqrt(max(var_r, 0.0))
    return np.sqrt(r), np.sqrt(max(r_hi, 0.0)), np.sqrt(num_i / den_i)

for cname in ["cand_v2_noft", "cand_v3_noft"]:
    yh = p7[cname + "__outputs"]
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    EA, EA_hi, EA_seq = grading_metric(yhA, yA)
    EB, EB_hi, EB_seq = grading_metric(yhB, yB)
    FA, FA_hi, FA_seq = grading_metric(yhA[:, 192:], yA[:, 192:])
    FB, FB_hi, FB_seq = grading_metric(yhB[:, 192:], yB[:, 192:])
    print(f"\n================ {cname} ================")
    print(f"  E_A = {EA:.5f} (8-seq 95%hi={EA_hi:.5f}) | per-seq={np.round(EA_seq, 4)}")
    print(f"  E_B = {EB:.5f} (8-seq 95%hi={EB_hi:.5f}) | per-seq={np.round(EB_seq, 4)}")
    print(f"  F_A = {FA:.5f} (8-seq 95%hi={FA_hi:.5f}) | per-seq={np.round(FA_seq, 4)}")
    print(f"  F_B = {FB:.5f} (8-seq 95%hi={FB_hi:.5f}) | per-seq={np.round(FB_seq, 4)}")
    for k in range(4):
        print(f"    yA[{k}]: rms={np.sqrt(np.mean((yhA[:,:,k]-yA[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhA[:,192:,k]-yA[:,192:,k])**2)):.5f}) | "
              f"yB[{k}]: rms={np.sqrt(np.mean((yhB[:,:,k]-yB[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhB[:,192:,k]-yB[:,192:,k])**2)):.5f})")

# --- Multi-basin pure weight-space check for 2x(0.954) basin vs 1x(0.954) basin! ---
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

# Test what happens to VA[1] when we ALSO give VA[1] (and all 8 outputs!) weight in W_tot AND test multiple basins!
# Wait: why was VA[1] = 0.0313 in cand_v3_noft? Let's check which eigenmode of A16 VA[1] sits on!
print("\n=== WHICH EIGENMODES OF A16 DRIVE VA[1]?! ===")
for i in np.argsort(-np.abs(lam16)):
    c_mode = np.linalg.norm(V16_inv[i] @ B16 @ linalg.sqrtm(Rx[0]).real) / (1.0 - abs(lam16[i]))
    va1_m = abs(VA16[1] @ V16[:, i]) * c_mode
    va0_m = abs(VA16[0] @ V16[:, i]) * c_mode
    print(f"  lam={lam16[i].real:+.4f}{lam16[i].imag:+.4f}j: VA[0]_contrib~{va0_m:.4f}, VA[1]_contrib~{va1_m:.4f}, |VA[1]*r|={abs(VA16[1]@V16[:,i]):.2f}, |l*b16|={abs(V16_inv[i]@b16):.5f}")

# Now test multi-start (including modal-12 inits keeping both 0.954 poles AND cand_kkt_rzn's L12!) on cand_v3_noft's EXACT objective!
def gw(M, U, Tmap, rw=0.50, zf=0.50, nw=0.70):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    z0 = sig(M["b_iz"][S] + M["b_hz"][S])
    V_S = M["V"][:, S]
    W_SS = np.vstack([M["W_hr"][np.ix_(S, S)], M["W_hz"][np.ix_(S, S)], M["W_hn"][np.ix_(S, S)]])
    u_w = np.sqrt(np.sum(V_S**2, axis=0) + 0.05 * np.sum(W_SS**2, axis=0))
    u_w = u_w / np.mean(u_w)
    return np.vstack([(u_w * rw)[:, None] * Sr, (u_w * np.maximum(zf, z0))[:, None] * Sz, (u_w * nw)[:, None] * Sn])

CA = gw(A, A["U"], np.eye(16)); CB = gw(B, B["U"], T)
P_ref = P11_x + P11_b
W_tot = 2.5 * ((VA16.T@VA16)/np.trace(VA16@P_ref@VA16.T) + (VB16.T@VB16)/np.trace(VB16@P_ref@VB16.T)) + \
        1.5 * ((CA.T@CA)/np.trace(CA@P_ref@CA.T) + (CB.T@CB)/np.trace(CB@P_ref@CB.T))
w_ss = 0.5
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

# Build 4 diverse initializations: BT(W_tot), BT(V_only), cand_kkt_rzn's L12 (which kept 2x 0.954!), and top-12 slow eigenmodes of A16!
inits = []
for nm, Wm in [("BT_tot", W_tot), ("BT_Vonly", VA16.T@VA16 + VB16.T@VB16)]:
    Q_m = linalg.solve_discrete_lyapunov(A16.T, Wm)
    ep, Vp = linalg.eigh(P11_u); Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q_m);   Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    Ub, sb, Vbt = linalg.svd(Lq @ Rp.T); sinv = 1.0 / np.sqrt(np.maximum(sb, 1e-30))
    Tb = Rp.T @ Vbt.T @ np.diag(sinv); Ti = np.diag(sinv) @ Ub.T @ Lq
    inits.append((nm, np.concatenate([(Ti @ A16 @ Tb)[:12, :12].ravel(), (Ti @ B16)[:12].ravel(), (Ti @ b16)[:12].ravel()])))

c_rzn = np.load("/work/cand_kkt_rzn.npz")
inits.append(("from_rzn", np.concatenate([c_rzn["W_hh"][88:132][:12, :12].ravel(), (c_rzn["W_ih"][88:132][:12]/1e-4).ravel(), (c_rzn["b_ih"][88:132][:12]/1e-4).ravel()])))

# Also random stable init!
rng = np.random.default_rng(99)
Ah_r = 0.85 * linalg.orth(rng.normal(size=(12, 12)))
inits.append(("rand_orth", np.concatenate([Ah_r.ravel(), (0.01*rng.normal(size=(12,8))).ravel(), (0.002*rng.normal(size=(12,))).ravel()])))

print("\n=== MULTI-BASIN GLOBAL OPTIMIZATION CHECK ON cand_v3_noft OBJECTIVE ===")
for nm, thi in inits:
    res = optimize.minimize(fg, thi, method="L-BFGS-B", jac=True, options={"maxiter": 800, "maxfun": 2500, "ftol": 1e-14, "gtol": 1e-9})
    ev = np.linalg.eigvals(res.x[:144].reshape(12, 12))
    # compute VA[0..3]
    Ah = res.x[:144].reshape(12, 12); Bh = res.x[144:240].reshape(12, 8); bh = res.x[240:252]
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
    M_s = linalg.solve(P22 + 1e-15*np.eye(12), P12.T, assume_a='pos').T
    E_s = (P11_x + P11_b) - M_s @ (P12_x + P12_b).T - (P12_x + P12_b) @ M_s.T + M_s @ (P22_x + P22_b) @ M_s.T
    va_e = np.sqrt(np.maximum(np.diag(VA16 @ E_s @ VA16.T), 0))
    print(f"  [{nm:9s}] fun={res.fun:.6f} nit={res.nit:3d} VA={np.round(va_e,4)} | top4_eigs={np.round(ev[np.argsort(-np.abs(ev))][:4], 4)}")
