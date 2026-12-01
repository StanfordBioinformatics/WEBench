# WHY: Compute exact analytical L2 reduction errors of the 16D shared LTI system L to m=10..15 states (via BT, SPA, and modal truncation under the analytic input law) and inspect the internal block structure and unit importance of S_A and S_B.
import numpy as np
from scipy import linalg

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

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
    B_aug = np.hstack([B_Lx, b_L[:, None]])
    P = linalg.solve_discrete_lyapunov(A_LL, B_aug @ B_aug.T)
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

A = get_full("A")
B = get_full("B")

def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = Am @ cur
    return np.hstack(cols)

KA = ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:, None]]), 16)
KB = ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:, None]]), 16)
T = linalg.lstsq(KA.T, KB.T)[0].T

A16, B16, b16 = A["A16"], A["B16"], A["b16"]
VA16 = A["V"][:, A["L"]] @ A["U"]
VB16 = B["V"][:, B["L"]] @ B["U"] @ T
SA_r16 = A["W_hr"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_z16 = A["W_hz"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_n16 = A["W_hn"][np.ix_(A["S"], A["L"])] @ A["U"]
SB_r16 = B["W_hr"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_z16 = B["W_hz"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_n16 = B["W_hn"][np.ix_(B["S"], B["L"])] @ B["U"] @ T

CSA = np.vstack([SA_r16, SA_z16, SA_n16])
CSB = np.vstack([SB_r16, SB_z16, SB_n16])

# Analytic input law autocorrelation R_x(tau)
var_012 = np.mean((np.arange(-64, 65) / 64.0) ** 2)
L_vals = np.arange(8, 49)
acf_012 = np.array([var_012 * np.mean(np.maximum(L_vals - tau, 0)) / np.mean(L_vals) for tau in range(50)])
a_vals = np.arange(16, 65) / 64.0
var_345 = np.mean([np.mean((np.arange(-int(round(a*64)), int(round(a*64))+1) / 64.0) ** 2) for a in a_vals])
Ea2_67 = np.mean((np.arange(32, 65) / 64.0) ** 2)
p_same_67 = [2.0/25.0, 1.0/25.0, 1.0/75.0]
Cov67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])

def get_Rx(tau):
    R = np.zeros((8, 8))
    R[0,0] = R[1,1] = R[2,2] = acf_012[tau]
    if tau == 0:
        R[3,3] = R[4,4] = R[5,5] = var_345
    if tau < 3:
        R[6:8, 6:8] = p_same_67[tau] * Cov67
    return R

def steady_state_cov(Am, Bm):
    """Exact steady-state covariance of s(t) = Am s(t-1) + Bm x_t under public input law."""
    n = Am.shape[0]
    Q = Bm @ get_Rx(0) @ Bm.T
    Atau = np.eye(n)
    for tau in range(1, 49):
        Atau = Atau @ Am
        term = Atau @ Bm @ get_Rx(tau) @ Bm.T
        Q += term + term.T
    return linalg.solve_discrete_lyapunov(Am, Q)

def eval_lti_reduction(Ah, Bh, bh, C_VA_h, C_VB_h, C_SA_h, C_SB_h, dc_shift_VA=0, dc_shift_VB=0, dc_shift_SA=0, dc_shift_SB=0):
    """Compute exact steady-state RMS error of (Ah, Bh, bh, C_h) vs exact 16D system under public input law."""
    m = Ah.shape[0]
    A_err = linalg.block_diag(A16, Ah)
    B_err = np.vstack([B16, Bh])
    P_err = steady_state_cov(A_err, B_err)
    s_mean_true = linalg.solve(np.eye(16) - A16, b16)
    s_mean_hat = linalg.solve(np.eye(m) - Ah, bh)
    res = {}
    for name, C_true, C_hat, dcs in [
        ("VA", VA16, C_VA_h, dc_shift_VA),
        ("VB", VB16, C_VB_h, dc_shift_VB),
        ("SA", CSA,  C_SA_h, dc_shift_SA),
        ("SB", CSB,  C_SB_h, dc_shift_SB),
    ]:
        C_diff = np.hstack([C_true, -C_hat])
        var_err = np.trace(C_diff @ P_err @ C_diff.T)
        mean_err = np.linalg.norm(C_true @ s_mean_true - C_hat @ s_mean_hat - dcs)**2
        var_ref = np.trace(C_true @ P_err[:16, :16] @ C_true.T)
        # Note: for VA and VB, total output variance of all 4 outputs is ~ 4.0 (each ~1.0), whereas V_L drives 2 outputs (var ~2.0)
        res[name] = (np.sqrt(var_err + mean_err), np.sqrt((var_err + mean_err) / max(var_ref, 1e-12)))
    return res

# Compute P_law for the exact 16D system
P_law = steady_state_cov(A16, B16)

# Weighting for balanced truncation:
# Notice S-gate perturbations get attenuated by derivative (~0.25 for r, z and ~1 for n) and V_S!
# Let's construct an analytic weight-based scaling for C_S vs C_V:
# For gate r: dr ~ 0.25 * du_r; gate z: dz ~ 0.25 * du_z; gate n: dn ~ du_n.
# Let's test several relative weights w_S in Q = Q_V + w_S * Q_S!
C_V_both = np.vstack([VA16, VB16])
# Also create derivative-scaled C_S (0.25 for r and z, 1.0 for n)
CSA_sc = np.vstack([0.25 * SA_r16, 0.25 * SA_z16, 1.0 * SA_n16])
CSB_sc = np.vstack([0.25 * SB_r16, 0.25 * SB_z16, 1.0 * SB_n16])
C_S_sc_both = np.vstack([CSA_sc, CSB_sc])
Q_V = linalg.solve_discrete_lyapunov(A16.T, C_V_both.T @ C_V_both)
Q_S_sc = linalg.solve_discrete_lyapunov(A16.T, C_S_sc_both.T @ C_S_sc_both)

def balanced_transform(P, Q):
    # Square-root balancing: P = R^T R, Q = L^T L, SVD(L R^T) = U S V^T
    # Wait: use eigendecomposition for robustness
    ep, Vp = linalg.eigh(P)
    Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T # R^T R = P
    eq, Vq = linalg.eigh(Q)
    Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T # L^T L = Q
    U, s, Vt = linalg.svd(Lq @ Rp.T)
    # T_bal s_bal = s_orig => s_bal = T_inv s_orig
    # T_bal = Rp^T V S^{-1/2}, T_inv = S^{-1/2} U^T Lq
    s_inv_half = 1.0 / np.sqrt(np.maximum(s, 1e-30))
    T_bal = Rp.T @ Vt.T @ np.diag(s_inv_half)
    T_inv = np.diag(s_inv_half) @ U.T @ Lq
    return T_bal, T_inv, s

print("=== ANALYTIC L2 ERRORS FOR BALANCED TRUNCATION (BT) AND SPA (DC-MATCHED) OF 16D L ===")
for w_S in [0.01, 0.1, 0.5, 1.0]:
    Q_use = Q_V + w_S * Q_S_sc
    T_bal, T_inv, hsvs = balanced_transform(P_law, Q_use)
    Ab = T_inv @ A16 @ T_bal
    Bb = T_inv @ B16
    bb = T_inv @ b16
    VAb = VA16 @ T_bal
    VBb = VB16 @ T_bal
    CSAb = CSA @ T_bal
    CSBb = CSB @ T_bal
    print(f"\n--- w_S = {w_S} (HSVs[10..16] = {np.round(hsvs[10:], 4)}) ---")
    for m in [15, 14, 13, 12, 11]:
        # 1) Direct BT (with exact DC mean absorbed into output/gate biases!)
        A11, A12 = Ab[:m, :m], Ab[:m, m:]
        A21, A22 = Ab[m:, :m], Ab[m:, m:]
        B1, B2 = Bb[:m], Bb[m:]
        b1, b2 = bb[:m], bb[m:]
        # Exact steady-state mean of truncated part -> absorb into biases!
        s_mean_b = linalg.solve(np.eye(16) - Ab, bb)
        s1_mean_bt = linalg.solve(np.eye(m) - A11, b1)
        dcs_VA = VAb @ s_mean_b - VAb[:, :m] @ s1_mean_bt
        dcs_VB = VBb @ s_mean_b - VBb[:, :m] @ s1_mean_bt
        dcs_SA = CSAb @ s_mean_b - CSAb[:, :m] @ s1_mean_bt
        dcs_SB = CSBb @ s_mean_b - CSBb[:, :m] @ s1_mean_bt
        r_bt = eval_lti_reduction(A11, B1, b1, VAb[:, :m], VBb[:, :m], CSAb[:, :m], CSBb[:, :m], dcs_VA, dcs_VB, dcs_SA, dcs_SB)
        # 2) SPA without feedthrough (state-only SPA: s2(t) ~ (I - A22)^-1 (A21 s1(t) + b2), and in A11: + A12 (I-A22)^-1 A21, in B1: + A12 (I-A22)^-1 B2)
        M22 = linalg.inv(np.eye(16 - m) - A22)
        A_spa = A11 + A12 @ M22 @ A21
        B_spa = B1 + A12 @ M22 @ B2
        b_spa = b1 + A12 @ M22 @ b2
        VA_spa = VAb[:, :m] + VAb[:, m:] @ M22 @ A21
        VB_spa = VBb[:, :m] + VBb[:, m:] @ M22 @ A21
        SA_spa = CSAb[:, :m] + CSAb[:, m:] @ M22 @ A21
        SB_spa = CSBb[:, :m] + CSBb[:, m:] @ M22 @ A21
        # Exact DC shifts for SPA
        s1_mean_spa = linalg.solve(np.eye(m) - A_spa, b_spa)
        r_spa = eval_lti_reduction(
            A_spa, B_spa, b_spa, VA_spa, VB_spa, SA_spa, SB_spa,
            VAb @ s_mean_b - VA_spa @ s1_mean_spa,
            VBb @ s_mean_b - VB_spa @ s1_mean_spa,
            CSAb @ s_mean_b - SA_spa @ s1_mean_spa,
            CSBb @ s_mean_b - SB_spa @ s1_mean_spa,
        )
        print(f"  m={m:2d} BT : VA_rms={r_bt['VA'][0]:.4f}({r_bt['VA'][1]:.3%}) VB_rms={r_bt['VB'][0]:.4f}({r_bt['VB'][1]:.3%}) | SA_rms={r_bt['SA'][0]:.4f}({r_bt['SA'][1]:.2%}) SB_rms={r_bt['SB'][0]:.4f}({r_bt['SB'][1]:.2%})")
        print(f"  m={m:2d} SPA: VA_rms={r_spa['VA'][0]:.4f}({r_spa['VA'][1]:.3%}) VB_rms={r_spa['VB'][0]:.4f}({r_spa['VB'][1]:.3%}) | SA_rms={r_spa['SA'][0]:.4f}({r_spa['SA'][1]:.2%}) SB_rms={r_spa['SB'][0]:.4f}({r_spa['SB'][1]:.2%})")

# Also inspect internal block structure of S_A and S_B!
print("\n=== INTERNAL SUBGROUP COUPLING IN S_A AND S_B ===")
# For A_S: split into g1={8, 12, 15} (y[1] units) and g2=rest (y[2] units)
g1A = np.array([8, 12, 15])
g2A = np.array([i for i in range(16) if i not in g1A])
SA = A["S"]
for gname in ["r", "z", "n"]:
    M_ss = A["W_h" + gname][np.ix_(SA, SA)]
    print(f"  A W_h{gname}[S,S]: |g1<-g1|={np.linalg.norm(M_ss[np.ix_(g1A,g1A)]):.3f}, |g1<-g2|={np.linalg.norm(M_ss[np.ix_(g1A,g2A)]):.3f}, "
          f"|g2<-g1|={np.linalg.norm(M_ss[np.ix_(g2A,g1A)]):.3f}, |g2<-g2|={np.linalg.norm(M_ss[np.ix_(g2A,g2A)]):.3f}")

# For B_S: split into g1={1, 3, 11, 13} (ch7 / y[0] units) and g2=rest (y[3] units)
g1B = np.array([1, 3, 11, 13])
g2B = np.array([i for i in range(16) if i not in g1B])
SB = B["S"]
for gname in ["r", "z", "n"]:
    M_ss = B["W_h" + gname][np.ix_(SB, SB)]
    print(f"  B W_h{gname}[S,S]: |g1<-g1|={np.linalg.norm(M_ss[np.ix_(g1B,g1B)]):.3f}, |g1<-g2|={np.linalg.norm(M_ss[np.ix_(g1B,g2B)]):.3f}, "
          f"|g2<-g1|={np.linalg.norm(M_ss[np.ix_(g2B,g1B)]):.3f}, |g2<-g2|={np.linalg.norm(M_ss[np.ix_(g2B,g2B)]):.3f}")
