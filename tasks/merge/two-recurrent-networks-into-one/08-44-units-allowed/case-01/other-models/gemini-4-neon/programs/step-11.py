# WHY: Build two 44-unit merged GRU candidates (cand_bt12.npz and cand_h2ft12.npz) purely from weight-space LTI extraction and closed-form Lyapunov H2 model order reduction under the public input law R_x(tau).
import numpy as np
from scipy import linalg, optimize
import time

t0 = time.time()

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
CSA_rz = np.vstack([SA_r16, SA_z16])
CSB_rz = np.vstack([SB_r16, SB_z16])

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
    if tau == 0:
        Rx[tau, 3, 3] = Rx[tau, 4, 4] = Rx[tau, 5, 5] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * Cov67

# Precompute powers A16^tau @ B16 @ Rx[tau] for tau=0..48!
AB_Rx = np.zeros((49, 16, 8))
B_RxT = np.zeros((49, 16, 8))
A16t = np.eye(16)
for tau in range(49):
    AB_Rx[tau] = A16t @ B16 @ Rx[tau]
    B_RxT[tau] = B16 @ Rx[tau].T
    A16t = A16t @ A16
Q11 = AB_Rx[0] @ B16.T + sum(AB_Rx[t] @ B16.T + B16 @ AB_Rx[t].T for t in range(1, 49))
P11 = linalg.solve_discrete_lyapunov(A16, Q11)
Cx1 = np.zeros((16, 8))
A16t = np.eye(16)
for k in range(48):
    Cx1 += A16t @ B16 @ Rx[k + 1]
    A16t = A16t @ A16

# Precompute eigendecomposition of A16 for ULTRA-FAST Sylvester solve P12 = A16 P12 Ah^T + Q12!
# Wait: A16 is diagonalizable! A16 = V16 diag(lam16) V16^-1.
# In eigenbasis of A16: P12_e = diag(lam16) P12_e Ah^T + Q12_e.
# For each 2x2 block k of Ah: row i of P12_e (length 2) satisfies p_i (I_2 - lam_i M_k^T) = q_i -> vectorized 2x2 inverse!
lam16, V16 = linalg.eig(A16)
V16_inv = linalg.inv(V16)
AB_Rx_e = np.einsum("ij,tjk->tik", V16_inv, AB_Rx) # (49, 16, 8)
B_RxT_e = np.einsum("ij,tjk->tik", V16_inv, B_RxT) # (49, 16, 8)
B16_e = V16_inv @ B16

def fast_covs_blk(blks, Bh):
    """blks: (6, 2, 2), Bh: (12, 8). Ultra-fast exact P12, P22, Cx2."""
    # Compute powers of each 2x2 block for tau = 0..48: shape (49, 6, 2, 2)
    Bh6 = Bh.reshape(6, 2, 8)
    # Build Ah^tau Bh for tau = 0..48: shape (49, 6, 2, 8)
    ABh = np.empty((49, 6, 2, 8))
    ABh[0] = Bh6
    for tau in range(1, 49):
        ABh[tau] = np.einsum("kij,kjl->kil", blks, ABh[tau - 1])
    ABh_flat = ABh.reshape(49, 12, 8)

    # Cx2 = sum_{k=0}^{47} ABh[k] @ Rx[k+1]
    Cx2 = np.einsum("tik,tkj->ij", ABh_flat[:48], Rx[1:49])

    # Q22 = Bh Rx[0] Bh^T + sum_{tau=1}^{48} (ABh[tau] Rx[tau] Bh^T + h.c.)
    # Notice Rx[tau] is symmetric!
    ABh_Rx = np.einsum("tik,tkj->tij", ABh_flat, Rx[:49]) # (49, 12, 8)
    T22 = np.einsum("tik,jk->ij", ABh_Rx[1:], Bh)
    Q22 = ABh_Rx[0] @ Bh.T + T22 + T22.T

    # Q12_e = AB_Rx_e[0] @ Bh^T + sum_{tau=1}^{48} (AB_Rx_e[tau] @ Bh^T + B_RxT_e[tau] @ ABh_flat[tau]^T)
    Q12_e = AB_Rx_e[0] @ Bh.T + np.einsum("tik,jk->ij", AB_Rx_e[1:], Bh) + np.einsum("tik,tjk->ij", B_RxT_e[1:], ABh_flat[1:])

    # Solve P12_e = diag(lam16) P12_e Ah^T + Q12_e block by block (6 blocks of 2x2)
    P12_e = np.empty((16, 12), dtype=np.complex128)
    for k in range(6):
        MkT = blks[k].T # (2, 2)
        # For all 16 rows i: A_sys[i] = I_2 - lam16[i] * MkT^T = I_2 - lam16[i] * blks[k]
        # Wait: p_i (I - lam_i Mk^T) = q_i => (I - lam_i Mk) p_i^T = q_i^T
        # 2x2 explicit solve!
        a = 1.0 - lam16 * blks[k, 0, 0]
        b = -lam16 * blks[k, 0, 1]
        c = -lam16 * blks[k, 1, 0]
        d = 1.0 - lam16 * blks[k, 1, 1]
        det = a * d - b * c
        q0 = Q12_e[:, 2*k]
        q1 = Q12_e[:, 2*k+1]
        P12_e[:, 2*k]   = ( d * q0 - b * q1) / det
        P12_e[:, 2*k+1] = (-c * q0 + a * q1) / det
    P12 = (V16 @ P12_e).real

    # Solve P22 = Ah P22 Ah^T + Q22 via 21 small 4x4 systems (block (k, l) for k <= l)
    P22 = np.empty((12, 12))
    I4 = np.eye(4)
    for k in range(6):
        Mk = blks[k]
        for l in range(k, 6):
            Ml = blks[l]
            # vec(P_kl) = (Ml kron Mk) vec(P_kl) + vec(Q_kl)
            # In row-major: (Mk kron Ml) @ P_kl.ravel() = (Mk @ P_kl @ Ml^T).ravel()
            K4 = I4 - np.kron(Mk, Ml)
            qkl = Q22[2*k:2*k+2, 2*l:2*l+2].ravel()
            pkl = linalg.solve(K4, qkl).reshape(2, 2)
            P22[2*k:2*k+2, 2*l:2*l+2] = pkl
            if k != l:
                P22[2*l:2*l+2, 2*k:2*k+2] = pkl.T
    return P12, P22, Cx2

# Weight-space sensitivity weighting for CSA and CSB:
# Derivative of r, z is 0.25, derivative of n is 1.0.
# Also scale each S unit by sqrt(||V_S[:, i]||^2 + 0.1 * ||W_SS[:, i]||^2)? Let's check uniform unit weights vs V-weighted!
# Actually keep it very principled: 0.25 for r, 0.25 for z, 1.0 for n!
CSA_sc = np.vstack([0.25 * SA_r16, 0.25 * SA_z16, 1.0 * SA_n16])
CSB_sc = np.vstack([0.25 * SB_r16, 0.25 * SB_z16, 1.0 * SB_n16])
C_V_both = np.vstack([VA16, VB16])
C_S_sc_both = np.vstack([CSA_sc, CSB_sc])
Q_V = linalg.solve_discrete_lyapunov(A16.T, C_V_both.T @ C_V_both)
Q_S_sc = linalg.solve_discrete_lyapunov(A16.T, C_S_sc_both.T @ C_S_sc_both)

def balanced_transform(P, Q):
    ep, Vp = linalg.eigh(P)
    Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q)
    Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    U, s, Vt = linalg.svd(Lq @ Rp.T)
    s_inv_half = 1.0 / np.sqrt(np.maximum(s, 1e-30))
    return Rp.T @ Vt.T @ np.diag(s_inv_half), np.diag(s_inv_half) @ U.T @ Lq, s

def to_block_diag_2x2(A12, B12):
    ev, vr = linalg.eig(A12)
    real_idx = [i for i in range(12) if abs(ev[i].imag) <= 1e-10]
    used = np.zeros(12, dtype=bool)
    cols = []
    for i in range(12):
        if used[i] or abs(ev[i].imag) <= 1e-10:
            continue
        j = np.argmin([abs(ev[k] - ev[i].conj()) if (k != i and not used[k]) else 1e9 for k in range(12)])
        used[i] = used[j] = True
        cols.extend([vr[:, i].real, vr[:, i].imag])
    for i in real_idx:
        cols.append(vr[:, i].real)
    M_tr = np.column_stack(cols)
    Ab = linalg.solve(M_tr, A12 @ M_tr)
    Bb = linalg.solve(M_tr, B12)
    blks = np.array([Ab[2*k:2*k+2, 2*k:2*k+2] for k in range(6)])
    return blks, Bb

# Verify fast_covs_blk accuracy against full Lyapunov!
T_bal, T_inv, _ = balanced_transform(P11, Q_V + 0.1 * Q_S_sc)
A12_bt = (T_inv @ A16 @ T_bal)[:12, :12]
B12_bt = (T_inv @ B16)[:12]
blks_bt, Bb_bt = to_block_diag_2x2(A12_bt, B12_bt)
P12_f, P22_f, Cx2_f = fast_covs_blk(blks_bt, Bb_bt)
# Quick cross-check on BT
print(f"fast_covs_blk setup done in {time.time()-t0:.2f}s, P22 min eig = {linalg.eigvalsh(P22_f).min():.3e}")

# Function to assemble a 44-unit merged GRU npz from (Ah, Bh) and options
def build_merged_gru(Ah, Bh, use_ft_rz=False, eps=1e-4, filename="/work/cand.npz"):
    m = Ah.shape[0]
    assert m == 12
    # Compute exact steady-state covariances for general Ah
    A_blk = linalg.block_diag(A16, Ah)
    # Build Q_blk
    def drive(Aa, Ba, Ab, Bb):
        Q = Ba @ Rx[0] @ Bb.T
        Aat, Abt = np.eye(Aa.shape[0]), np.eye(Ab.shape[0])
        for tau in range(1, 49):
            Aat, Abt = Aat @ Aa, Abt @ Ab
            Q += Aat @ Ba @ Rx[tau] @ Bb.T + Ba @ Rx[tau].T @ Bb.T @ Abt.T
        return Q
    Q_blk = np.block([[Q11, drive(A16, B16, Ah, Bh)], [drive(Ah, Bh, A16, B16), drive(Ah, Bh, Ah, Bh)]])
    P_blk = linalg.solve_discrete_lyapunov(A_blk, Q_blk)
    P12 = P_blk[:16, 16:]
    P22 = P_blk[16:, 16:]
    Cx2 = np.zeros((m, 8))
    Aht = np.eye(m)
    for k in range(48):
        Cx2 += Aht @ Bh @ Rx[k + 1]
        Aht = Aht @ Ah

    # Whiten state coordinates so P22_w = I_12 (keeps all 12 hidden units well-conditioned with RMS = eps!)
    ep, Vp = linalg.eigh(P22)
    W_wh = np.diag(1.0 / np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T # s_w = W_wh @ s_h
    W_un = Vp @ np.diag(np.sqrt(np.maximum(ep, 1e-30)))         # s_h = W_un @ s_w
    Aw = W_wh @ Ah @ W_un
    Bw = W_wh @ Bh
    P12_w = P12 @ W_wh.T # E[s16 s_w^T], while P22_w = I_12!
    Cx2_w = W_wh @ Cx2

    # Optimal readouts (since P22_w = I_12, M_v = P12_w!)
    M_v = P12_w # (16, 12)
    E_v = P11 - M_v @ P12_w.T

    if use_ft_rz:
        # Predict s(t-1) from [s_w(t-1); x_t] for r and z gates (exact additive position!)
        G = np.block([[np.eye(m), Cx2_w], [Cx2_w.T, Rx[0]]])
        Rhs = np.hstack([P12_w, Cx1])
        M_rz = linalg.solve(G, Rhs.T, assume_a='pos').T # (16, 12+8)
        M_rz_s = M_rz[:, :m]
        M_rz_x = M_rz[:, m:]
        E_rz = P11 - M_rz @ Rhs.T
    else:
        M_rz_s = M_v
        M_rz_x = np.zeros((16, 8))
        E_rz = E_v

    # For n gate, W_in x_t is OUTSIDE r_t * (...), so use pure state readout M_v (exact!)
    M_n_s = M_v

    # Compute readout matrices in whitened coordinates s_w
    VA_w = VA16 @ M_v
    VB_w = VB16 @ M_v
    SAr_w, SAr_x = SA_r16 @ M_rz_s, SA_r16 @ M_rz_x
    SAz_w, SAz_x = SA_z16 @ M_rz_s, SA_z16 @ M_rz_x
    SAn_w = SA_n16 @ M_n_s
    SBr_w, SBr_x = SB_r16 @ M_rz_s, SB_r16 @ M_rz_x
    SBz_w, SBz_x = SB_z16 @ M_rz_s, SB_z16 @ M_rz_x
    SBn_w = SB_n16 @ M_n_s

    # Optimal constant bias bw (12,) matching steady-state + transient step response of b16!
    # True steady-state mean: s_mean = (I - A16)^-1 b16.
    # Transient error: sum_{t=1}^inf ||W^{1/2} (C A16^t s_mean - C_w Aw^t sw_mean)||^2
    # Minimize over sw_mean using observability Lyapunov!
    s_mean = linalg.solve(np.eye(16) - A16, b16)
    C_bias_true = np.vstack([VA16, VB16, 0.25*SA_r16, 0.25*SA_z16, SA_n16, 0.25*SB_r16, 0.25*SB_z16, SB_n16])
    C_bias_w    = np.vstack([VA_w, VB_w, 0.25*SAr_w,  0.25*SAz_w,  SAn_w,  0.25*SBr_w,  0.25*SBz_w,  SBn_w])
    # Cross and self Gramians of (A16, Aw) with C_bias:
    # Q_bb = sum_{t=1}^inf Aw^t^T C_w^T C_w Aw^t = Aw^T Q_22 Aw, etc.
    A_ob = linalg.block_diag(A16, Aw)
    C_ob = np.hstack([C_bias_true, C_bias_w])
    # Solve Q_ob = A_ob^T Q_ob A_ob + C_ob^T C_ob
    Q_ob = linalg.solve_discrete_lyapunov(A_ob.T, C_ob.T @ C_ob)
    Q_22_ob = Aw.T @ Q_ob[16:, 16:] @ Aw
    Q_21_ob = Aw.T @ Q_ob[16:, :16] @ A16
    sw_mean = linalg.solve(Q_22_ob + 1e-14*np.eye(m), Q_21_ob @ s_mean)
    bw = (np.eye(m) - Aw) @ sw_mean

    # Exact steady-state DC shifts to absorb residual mean into c and biases!
    dc_VA = VA16 @ s_mean - VA_w @ sw_mean
    dc_VB = VB16 @ s_mean - VB_w @ sw_mean
    dc_SAr = SA_r16 @ s_mean - SAr_w @ sw_mean
    dc_SAz = SA_z16 @ s_mean - SAz_w @ sw_mean
    dc_SAn = SA_n16 @ s_mean - SAn_w @ sw_mean
    dc_SBr = SB_r16 @ s_mean - SBr_w @ sw_mean
    dc_SBz = SB_z16 @ s_mean - SBz_w @ sw_mean
    dc_SBn = SB_n16 @ s_mean - SBn_w @ sw_mean

    # Assemble 44-unit GRU tensors!
    H = 44
    W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
    W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
    b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
    b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
    V_out = np.zeros((8, H)); c_out = np.zeros(8)

    # 1) Units 0..11: shared L12 with r = sig(40) = 1.0, z = sig(-40) = 0.0, state h = eps * s_w
    b_ir[0:12] = 40.0
    b_iz[0:12] = -40.0
    W_in[0:12] = eps * Bw
    W_hn[0:12, 0:12] = Aw
    b_in[0:12] = eps * bw

    # 2) Units 12..27: exact S_A
    SA = A["S"]
    W_ir[12:28] = A["W_ir"][SA] + SAr_x
    W_iz[12:28] = A["W_iz"][SA] + SAz_x
    W_in[12:28] = A["W_in"][SA]
    W_hr[12:28, 0:12]  = SAr_w / eps
    W_hz[12:28, 0:12]  = SAz_w / eps
    W_hn[12:28, 0:12]  = SAn_w / eps
    W_hr[12:28, 12:28] = A["W_hr"][np.ix_(SA, SA)]
    W_hz[12:28, 12:28] = A["W_hz"][np.ix_(SA, SA)]
    W_hn[12:28, 12:28] = A["W_hn"][np.ix_(SA, SA)]
    b_ir[12:28] = A["b_ir"][SA] + dc_SAr
    b_iz[12:28] = A["b_iz"][SA] + dc_SAz
    b_in[12:28] = A["b_in"][SA]
    b_hr[12:28] = A["b_hr"][SA]
    b_hz[12:28] = A["b_hz"][SA]
    b_hn[12:28] = A["b_hn"][SA] + dc_SAn # CRITICAL: inside r_t * (...)!

    # 3) Units 28..43: exact S_B
    SB = B["S"]
    W_ir[28:44] = B["W_ir"][SB] + SBr_x
    W_iz[28:44] = B["W_iz"][SB] + SBz_x
    W_in[28:44] = B["W_in"][SB]
    W_hr[28:44, 0:12]  = SBr_w / eps
    W_hz[28:44, 0:12]  = SBz_w / eps
    W_hn[28:44, 0:12]  = SBn_w / eps
    W_hr[28:44, 28:44] = B["W_hr"][np.ix_(SB, SB)]
    W_hz[28:44, 28:44] = B["W_hz"][np.ix_(SB, SB)]
    W_hn[28:44, 28:44] = B["W_hn"][np.ix_(SB, SB)]
    b_ir[28:44] = B["b_ir"][SB] + dc_SBr
    b_iz[28:44] = B["b_iz"][SB] + dc_SBz
    b_in[28:44] = B["b_in"][SB]
    b_hr[28:44] = B["b_hr"][SB]
    b_hz[28:44] = B["b_hz"][SB]
    b_hn[28:44] = B["b_hn"][SB] + dc_SBn # CRITICAL: inside r_t * (...)!

    # 4) Outputs V and c
    V_out[0:4, 0:12]  = VA_w / eps
    V_out[0:4, 12:28] = A["V"][:, SA]
    c_out[0:4]        = A["c"] + dc_VA

    V_out[4:8, 0:12]  = VB_w / eps
    V_out[4:8, 28:44] = B["V"][:, SB]
    c_out[4:8]        = B["c"] + dc_VB

    W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
    W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
    b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
    b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
    np.savez(filename, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out.astype(np.float64), c=c_out.astype(np.float64))

    # Print analytic metrics
    va_e = np.sqrt(max(np.trace(VA16 @ E_v @ VA16.T), 0.0))
    vb_e = np.sqrt(max(np.trace(VB16 @ E_v @ VB16.T), 0.0))
    sarz_e = np.sqrt(max(np.trace(CSA_rz @ E_rz @ CSA_rz.T), 0.0))
    san_e  = np.sqrt(max(np.trace(SA_n16 @ E_v @ SA_n16.T), 0.0))
    sbrz_e = np.sqrt(max(np.trace(CSB_rz @ E_rz @ CSB_rz.T), 0.0))
    sbn_e  = np.sqrt(max(np.trace(SB_n16 @ E_v @ SB_n16.T), 0.0))
    max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V_out).max(), np.abs(c_out).max())
    print(f"Saved {filename}: max_entry={max_w:.1f} | VA={va_e:.4f} VB={vb_e:.4f} | SArz={sarz_e:.4f} SAn={san_e:.4f} | SBrz={sbrz_e:.4f} SBn={sbn_e:.4f}")
    return va_e, vb_e

# Build Candidate 1: BT(w_S=0.1) + optimal C* (no ft)
build_merged_gru(A12_bt, B12_bt, use_ft_rz=False, eps=1e-4, filename="/work/cand_bt12.npz")

# Build Candidate 2: Fast analytic H2-optimal (Ah, Bh) with gate-derivative weighting & exact r,z feedthrough!
ref_VA = np.trace(VA16 @ P11 @ VA16.T)
ref_VB = np.trace(VB16 @ P11 @ VB16.T)
# Weight r,z by 0.25^2 and n by 1.0^2! Normalize SA_sc and SB_sc separately so A and B are balanced!
W_v = (VA16.T @ VA16) / ref_VA + (VB16.T @ VB16) / ref_VB
SA_rz_w = 0.25 * CSA_rz
SB_rz_w = 0.25 * CSB_rz
ref_SA_sc = np.trace(CSA_sc @ P11 @ CSA_sc.T)
ref_SB_sc = np.trace(CSB_sc @ P11 @ CSB_sc.T)
W_rz = (SA_rz_w.T @ SA_rz_w) / ref_SA_sc + (SB_rz_w.T @ SB_rz_w) / ref_SB_sc
W_n  = (SA_n16.T @ SA_n16) / ref_SA_sc + (SB_n16.T @ SB_n16) / ref_SB_sc

def obj_h2(theta):
    blks = theta[:24].reshape(6, 2, 2)
    Bh = theta[24:].reshape(12, 8)
    for k in range(6):
        M2 = blks[k]
        tr = M2[0,0] + M2[1,1]
        det = M2[0,0]*M2[1,1] - M2[0,1]*M2[1,0]
        disc = tr*tr - 4*det
        r = 0.5 * (abs(tr) + np.sqrt(disc)) if disc >= 0 else np.sqrt(max(det, 0.0))
        if r >= 0.992:
            return 1e6 + 1e4 * (r - 0.992)**2
    try:
        P12, P22, Cx2 = fast_covs_blk(blks, Bh)
        # Solve P22
        M_v = linalg.solve(P22 + 1e-14*np.eye(12), P12.T, assume_a='pos').T
        E_v = P11 - M_v @ P12.T
        G = np.block([[P22 + 1e-14*np.eye(12), Cx2], [Cx2.T, Rx[0]]])
        Rhs = np.hstack([P12, Cx1])
        M_rz = linalg.solve(G, Rhs.T, assume_a='pos').T
        E_rz = P11 - M_rz @ Rhs.T
        loss = np.trace((W_v + 0.5 * W_n) @ E_v) + 0.5 * np.trace(W_rz @ E_rz)
        return float(loss) if np.isfinite(loss) else 1e6
    except Exception:
        return 1e6

theta0 = np.concatenate([blks_bt.ravel(), Bb_bt.ravel()])
print(f"H2 init loss = {obj_h2(theta0):.6f}")
res = optimize.minimize(obj_h2, theta0, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-11})
print(f"H2 opt done in {time.time()-t0:.2f}s: nit={res.nit}, nfev={res.nfev}, loss={res.fun:.6f}")
blks_opt = res.x[:24].reshape(6, 2, 2)
Ah_opt = linalg.block_diag(*blks_opt)
Bh_opt = res.x[24:].reshape(12, 8)
ev_opt = np.linalg.eigvals(Ah_opt)
print("H2 opt eigs:", np.round(ev_opt[np.argsort(-np.abs(ev_opt))], 4))

build_merged_gru(Ah_opt, Bh_opt, use_ft_rz=True, eps=1e-4, filename="/work/cand_h2ft12.npz")
