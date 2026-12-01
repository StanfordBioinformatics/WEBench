# WHY: Inspect the geometry of b16 in the 16D L subspace, incorporate the exact closed-form step-response matrix P_b (and Q4 steady-state weight) into BT and analytic H2 optimization with zero static dc offsets, and build cand_bt12_b.npz and cand_h2_12_b.npz.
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

# Closed-form P11_x (zero-mean steady-state cov) and P11_b (exact average of s_b(t) s_b(t)^T over t=1..256!)
AB_Rx = np.zeros((49, 16, 8))
B_RxT = np.zeros((49, 16, 8))
A16t = np.eye(16)
for tau in range(49):
    AB_Rx[tau] = A16t @ B16 @ Rx[tau]
    B_RxT[tau] = B16 @ Rx[tau].T
    A16t = A16t @ A16
Q11 = AB_Rx[0] @ B16.T + sum(AB_Rx[t] @ B16.T + B16 @ AB_Rx[t].T for t in range(1, 49))
P11_x = linalg.solve_discrete_lyapunov(A16, Q11)

# Closed-form matrix formula for (1/T) sum_{t=1}^T s_b(t) sh_b(t)^T where s_b(t) = (I - A^t) s_star!
# Note: for S gates, S reads h_L(t-1), so t runs 0..255 (with s_b(0)=0)!
# For V, V reads h_L(t), so t runs 1..256! Difference is tiny (1/256), let's compute exact closed form for BOTH t=1..T and t=0..T-1!
def closed_form_step_gram(Aa, ba, Ab, bb, T_hor=256, start_zero=False):
    """Exact closed-form (1/T) sum_{t=start}^{start+T-1} sa(t) sb(t)^T where s(t) = (I - A^t) (I - A)^-1 b."""
    Ia, Ib = np.eye(Aa.shape[0]), np.eye(Ab.shape[0])
    sa = linalg.solve(Ia - Aa, ba)
    sb = linalg.solve(Ib - Ab, bb)
    # sum_{t=t0}^{t1} A^t = (A^{t0} - A^{t1+1}) (I - A)^-1
    t0_idx = 0 if start_zero else 1
    t1_idx = T_hor - 1 if start_zero else T_hor
    Aa_t0 = Ia if t0_idx == 0 else Aa
    Ab_t0 = Ib if t0_idx == 0 else Ab
    Aa_t1p1 = np.linalg.matrix_power(Aa, t1_idx + 1)
    Ab_t1p1 = np.linalg.matrix_power(Ab, t1_idx + 1)
    sum_Aa = linalg.solve((Ia - Aa).T, (Aa_t0 - Aa_t1p1).T).T # (Aa_t0 - Aa_t1p1) @ inv(I - Aa)
    sum_Ab = linalg.solve((Ib - Ab).T, (Ab_t0 - Ab_t1p1).T).T
    # sum_{t=t0}^{t1} Aa^t (sa sb^T) (Ab^t)^T solves X - Aa X Ab^T = Aa^{t0} M Ab^{t0}^T - Aa^{t1+1} M Ab^{t1+1}^T
    M = np.outer(sa, sb)
    Rhs = Aa_t0 @ M @ Ab_t0.T - Aa_t1p1 @ M @ Ab_t1p1.T
    # Solve X - Aa X Ab^T = Rhs via Schur / block Lyapunov? Or use eigenbasis of Aa/Ab!
    # For general small matrices (16x16 or 12x12), use exact Kronecker or Bartels-Stewart via eig:
    # Let's do a quick general solver via complex Schur of Aa and Ab (guaranteed exact, ~0.2ms)!
    Ta, Ua = linalg.schur(Aa, output='complex')
    Tb, Ub = linalg.schur(Ab, output='complex')
    # (Ua^H X Ub) - Ta (Ua^H X Ub) Tb^H = Ua^H Rhs Ub
    R = Ua.conj().T @ Rhs @ Ub
    na, nb = Aa.shape[0], Ab.shape[0]
    Y = np.zeros((na, nb), dtype=np.complex128)
    # Back-substitution: Ta is upper triangular, Tb^H is lower triangular!
    # Wait: (Ta Y Tb^H)_{ij} = sum_{k>=i, l>=j} Ta_{ik} Y_{kl} conj(Tb_{jl})
    # So solve for i from na-1 down to 0, j from nb-1 down to 0!
    Tb_c = Tb.conj()
    for i in range(na - 1, -1, -1):
        for j in range(nb - 1, -1, -1):
            # sum over (k,l) != (i,j) with k>=i, l>=j
            s_val = 0.0j
            if i + 1 < na:
                s_val += Ta[i, i+1:] @ Y[i+1:, j] * Tb_c[j, j]
            if j + 1 < nb:
                s_val += Ta[i, i:] @ (Y[i:, j+1:] @ Tb_c[j, j+1:])
            Y[i, j] = (R[i, j] + s_val) / (1.0 - Ta[i, i] * Tb_c[j, j])
    X = (Ua @ Y @ Ub.conj().T).real
    total = T_hor * M - np.outer(sum_Aa @ sa, sb) - np.outer(sa, sum_Ab @ sb) + X
    return total / T_hor

s_star16 = linalg.solve(np.eye(16) - A16, b16)
P11_b = closed_form_step_gram(A16, b16, A16, b16, T_hor=256, start_zero=False)
P11_b_ss = np.outer(s_star16, s_star16)

print("=== GEOMETRY OF b16 / s_star16 IN 16D STATE SPACE ===")
# Mahalanobis norm of s_star16 wrt P11_x:
mahal = np.sqrt(s_star16 @ linalg.solve(P11_x, s_star16))
print(f"  ||s_star16||_2 = {np.linalg.norm(s_star16):.5f}, sqrt(tr(P11_x)) = {np.sqrt(np.trace(P11_x)):.5f}, Mahalanobis ||s_star16||_{{P11_x^-1}} = {mahal:.3f}!!")
print(f"  RMS(VA s_star) = {np.linalg.norm(VA16 @ s_star16):.4f}, RMS(VB s_star) = {np.linalg.norm(VB16 @ s_star16):.4f}")
print(f"  RMS(CSA s_star) = {np.linalg.norm(CSA @ s_star16):.4f}, RMS(CSB s_star) = {np.linalg.norm(CSB @ s_star16):.4f}")
print(f"  ||b16||_2 = {np.linalg.norm(b16):.5f}, svals(B16) = {np.round(np.linalg.svd(B16, compute_uv=False), 5)}")
# Check eigenvalues of P11_b (effective rank of step trajectory s_b(t)!)
ev_Pb = np.sort(linalg.eigvalsh(P11_b))[::-1]
print(f"  sqrt(eig(P11_b)) top 6: {np.round(np.sqrt(np.maximum(ev_Pb[:6], 0)), 6)}")

# Fast eigenbasis solver for BOTH x-cov and b-step-gram when Ah is 6 blocks of 2x2!
lam16, V16 = linalg.eig(A16)
V16_inv = linalg.inv(V16)
AB_Rx_e = np.einsum("ij,tjk->tik", V16_inv, AB_Rx)
B_RxT_e = np.einsum("ij,tjk->tik", V16_inv, B_RxT)
Cx1 = np.zeros((16, 8))
A16t = np.eye(16)
for k in range(48):
    Cx1 += A16t @ B16 @ Rx[k + 1]
    A16t = A16t @ A16

# Precompute s_star16 in eigenbasis of A16 for ULTRA-FAST closed-form P12_b!
s_star16_e = V16_inv @ s_star16
sum_A16_s = ((lam16 - lam16**257) / (1.0 - lam16)) * s_star16_e # in eig basis, for t=1..256
s16_pow1 = lam16 * s_star16_e
s16_pow257 = (lam16**257) * s_star16_e

def fast_covs_with_bias(blks, Bh, bh, T_hor=256):
    """Exact P12_x, P22_x, Cx2, AND exact closed-form P12_b, P22_b (for t=1..T_hor) and steady-state sh_star!"""
    Bh6 = Bh.reshape(6, 2, 8)
    ABh = np.empty((49, 6, 2, 8))
    ABh[0] = Bh6
    for tau in range(1, 49):
        ABh[tau] = np.einsum("kij,kjl->kil", blks, ABh[tau - 1])
    ABh_flat = ABh.reshape(49, 12, 8)
    Cx2 = np.einsum("tik,tkj->ij", ABh_flat[:48], Rx[1:49])

    ABh_Rx = np.einsum("tik,tkj->tij", ABh_flat, Rx[:49])
    T22 = np.einsum("tik,jk->ij", ABh_Rx[1:], Bh)
    Q22 = ABh_Rx[0] @ Bh.T + T22 + T22.T
    Q12_e = AB_Rx_e[0] @ Bh.T + np.einsum("tik,jk->ij", AB_Rx_e[1:], Bh) + np.einsum("tik,tjk->ij", B_RxT_e[1:], ABh_flat[1:])

    # Solve P12_x
    P12_e = np.empty((16, 12), dtype=np.complex128)
    # Also compute sh_star, sum_Ah_sh, Ah^1 sh_star, Ah^{T+1} sh_star per 2x2 block!
    sh_star = np.empty(12)
    sum_Ah_s = np.empty(12)
    sh_pow1 = np.empty(12)
    sh_powTp1 = np.empty(12)
    I2 = np.eye(2)
    for k in range(6):
        Mk = blks[k]
        # steady state for block k
        invImM = linalg.inv(I2 - Mk)
        sk = invImM @ bh[2*k:2*k+2]
        sh_star[2*k:2*k+2] = sk
        Mk_Tp1 = np.linalg.matrix_power(Mk, T_hor + 1)
        sh_pow1[2*k:2*k+2] = Mk @ sk
        sh_powTp1[2*k:2*k+2] = Mk_Tp1 @ sk
        sum_Ah_s[2*k:2*k+2] = (Mk - Mk_Tp1) @ (invImM @ sk)

        a = 1.0 - lam16 * Mk[0, 0]
        b = -lam16 * Mk[0, 1]
        c = -lam16 * Mk[1, 0]
        d = 1.0 - lam16 * Mk[1, 1]
        det = a * d - b * c
        q0, q1 = Q12_e[:, 2*k], Q12_e[:, 2*k+1]
        P12_e[:, 2*k]   = ( d * q0 - b * q1) / det
        P12_e[:, 2*k+1] = (-c * q0 + a * q1) / det
    P12_x = (V16 @ P12_e).real

    # Closed-form P12_b:
    # X12_e satisfies X12_e - diag(lam16) X12_e Ah^T = s16_pow1 sh_pow1^T - s16_pow257 sh_powTp1^T
    R12_e = np.outer(s16_pow1, sh_pow1) - np.outer(s16_pow257, sh_powTp1)
    X12_e = np.empty((16, 12), dtype=np.complex128)
    for k in range(6):
        Mk = blks[k]
        a = 1.0 - lam16 * Mk[0, 0]
        b = -lam16 * Mk[0, 1]
        c = -lam16 * Mk[1, 0]
        d = 1.0 - lam16 * Mk[1, 1]
        det = a * d - b * c
        r0, r1 = R12_e[:, 2*k], R12_e[:, 2*k+1]
        X12_e[:, 2*k]   = ( d * r0 - b * r1) / det
        X12_e[:, 2*k+1] = (-c * r0 + a * r1) / det
    X12 = (V16 @ X12_e).real
    sum_A16_s_real = (V16 @ sum_A16_s).real
    P12_b = (T_hor * np.outer(s_star16, sh_star) - np.outer(sum_A16_s_real, sh_star) - np.outer(s_star16, sum_Ah_s) + X12) / T_hor

    # Solve P22_x and X22_b via 21 small 4x4 solves
    P22_x = np.empty((12, 12))
    X22_b = np.empty((12, 12))
    R22_b = np.outer(sh_pow1, sh_pow1) - np.outer(sh_powTp1, sh_powTp1)
    I4 = np.eye(4)
    for k in range(6):
        Mk = blks[k]
        for l in range(k, 6):
            Ml = blks[l]
            K4 = I4 - np.kron(Mk, Ml)
            rhs2 = np.column_stack([Q22[2*k:2*k+2, 2*l:2*l+2].ravel(), R22_b[2*k:2*k+2, 2*l:2*l+2].ravel()])
            sol2 = linalg.solve(K4, rhs2)
            pkl = sol2[:, 0].reshape(2, 2)
            xkl = sol2[:, 1].reshape(2, 2)
            P22_x[2*k:2*k+2, 2*l:2*l+2] = pkl
            X22_b[2*k:2*k+2, 2*l:2*l+2] = xkl
            if k != l:
                P22_x[2*l:2*l+2, 2*k:2*k+2] = pkl.T
                X22_b[2*l:2*l+2, 2*k:2*k+2] = xkl.T
    P22_b = (T_hor * np.outer(sh_star, sh_star) - np.outer(sum_Ah_s, sh_star) - np.outer(sh_star, sum_Ah_s) + X22_b) / T_hor

    return P12_x, P22_x, Cx2, P12_b, P22_b, sh_star

# Weight-space sensitivity weighting for S_A and S_B!
# Each unit i in S has gate sensitivities:
#   r: 0.25 (sig' <= 0.25), z: max(0.25, sig(b_z)) (slow integrators have steady-state gain z!), n: 1.0!
# Let's check what unit weights look like from weights alone:
def gate_weighted_CS(M, U, Tmap):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    bz = M["b_iz"][S] + M["b_hz"][S]
    z0 = sig(bz)
    # Slow integrators (high z0) are amplified by 1/(1-z0) on z-gate perturbation; fast units with tiny z0 barely feel z!
    # Also weight each unit by its output importance sqrt(||V_S[:, i]||^2 + 0.1 * ||W_SS[:, i]||^2)!
    V_S = M["V"][:, S]
    W_SS = np.vstack([M["W_hr"][np.ix_(S, S)], M["W_hz"][np.ix_(S, S)], M["W_hn"][np.ix_(S, S)]])
    u_w = np.sqrt(np.sum(V_S**2, axis=0) + 0.05 * np.sum(W_SS**2, axis=0))
    u_w = u_w / np.mean(u_w)
    wr = u_w * 0.25
    wz = u_w * np.maximum(0.20, z0)
    wn = u_w * 1.0
    return wr[:, None] * Sr, wz[:, None] * Sz, wn[:, None] * Sn

SAr_w, SAz_w, SAn_w = gate_weighted_CS(A, A["U"], np.eye(16))
SBr_w, SBz_w, SBn_w = gate_weighted_CS(B, B["U"], T)
CSA_w = np.vstack([SAr_w, SAz_w, SAn_w])
CSB_w = np.vstack([SBr_w, SBz_w, SBn_w])

# Balanced truncation INCLUDING P11_b (so b16 is IN the controllability Gramian!)
# Give P11_b weight 2.0 (covering both 1..256 and Q4 steady state!)
P11_tot = P11_x + P11_b + P11_b_ss
C_V_both = np.vstack([VA16, VB16])
C_S_w_both = np.vstack([CSA_w, CSB_w])
Q_V = linalg.solve_discrete_lyapunov(A16.T, C_V_both.T @ C_V_both)
Q_Sw = linalg.solve_discrete_lyapunov(A16.T, C_S_w_both.T @ C_S_w_both)

def balanced_transform(P, Q):
    ep, Vp = linalg.eigh(P)
    Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    eq, Vq = linalg.eigh(Q)
    Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
    U, s, Vt = linalg.svd(Lq @ Rp.T)
    s_inv_half = 1.0 / np.sqrt(np.maximum(s, 1e-30))
    return Rp.T @ Vt.T @ np.diag(s_inv_half), np.diag(s_inv_half) @ U.T @ Lq, s

def to_block_diag_2x2(A12, B12, b12):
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
    bb = linalg.solve(M_tr, b12)
    blks = np.array([Ab[2*k:2*k+2, 2*k:2*k+2] for k in range(6)])
    return blks, Bb, bb

T_bal, T_inv, hsvs = balanced_transform(P11_tot, Q_V + 0.5 * Q_Sw)
print("\n=== BALANCED TRUNCATION WITH P11_tot (INCLUDING b16!) ===")
print("  HSVs[8..16]:", np.round(hsvs[8:], 5))
A12_bt = (T_inv @ A16 @ T_bal)[:12, :12]
B12_bt = (T_inv @ B16)[:12]
b12_bt = (T_inv @ b16)[:12]
blks_bt, Bb_bt, bb_bt = to_block_diag_2x2(A12_bt, B12_bt, b12_bt)

# Verify fast_covs_with_bias against closed_form_step_gram!
P12x_f, P22x_f, Cx2_f, P12b_f, P22b_f, shs_f = fast_covs_with_bias(blks_bt, Bb_bt, bb_bt)
Ah_bt_blk = linalg.block_diag(*blks_bt)
P12b_chk = closed_form_step_gram(A16, b16, Ah_bt_blk, bb_bt, 256, False)
P22b_chk = closed_form_step_gram(Ah_bt_blk, bb_bt, Ah_bt_blk, bb_bt, 256, False)
print(f"  Verify fast P12_b err={np.linalg.norm(P12b_f - P12b_chk):.2e}, P22_b err={np.linalg.norm(P22b_f - P22b_chk):.2e}")

# Helper to build 44-unit GRU with ZERO static dc offsets!
def build_zero_dc_gru(blks, Bh, bh, use_ft_rz=True, eps=1e-4, w_ss=1.0, filename="/work/cand.npz"):
    Ah = linalg.block_diag(*blks)
    P12_x, P22_x, Cx2, P12_b, P22_b, sh_star = fast_covs_with_bias(blks, Bh, bh)
    # Total second-moment matrices (x-driven + t=1..256 step-bias + w_ss * Q4 steady-state bias!)
    P11_use = P11_x + P11_b + w_ss * P11_b_ss
    P12_use = P12_x + P12_b + w_ss * np.outer(s_star16, sh_star)
    P22_use = P22_x + P22_b + w_ss * np.outer(sh_star, sh_star)

    # Whiten coordinates so P22_use_w = I_12
    ep, Vp = linalg.eigh(P22_use)
    W_wh = np.diag(1.0 / np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    W_un = Vp @ np.diag(np.sqrt(np.maximum(ep, 1e-30)))
    Aw = W_wh @ Ah @ W_un
    Bw = W_wh @ Bh
    bw = W_wh @ bh
    P12_w = P12_use @ W_wh.T # E_tot[s16 s_w^T], with E_tot[s_w s_w^T] = I_12!
    Cx2_w = W_wh @ Cx2       # E[s_w(t-1) x_t^T] (note x_t is zero-mean so bias has 0 cross-cov with x_t!)

    M_v = P12_w # (16, 12)
    E_v_tot = P11_use - M_v @ P12_w.T
    # Separate zero-mean error, t=1..256 bias error, and steady-state bias error!
    P22_xw = W_wh @ P22_x @ W_wh.T
    P12_xw = P12_x @ W_wh.T
    E_v_x = P11_x - M_v @ P12_xw.T - P12_xw @ M_v.T + M_v @ P22_xw @ M_v.T
    P22_bw = W_wh @ P22_b @ W_wh.T
    P12_bw = P12_b @ W_wh.T
    E_v_b = P11_b - M_v @ P12_bw.T - P12_bw @ M_v.T + M_v @ P22_bw @ M_v.T
    sw_star = W_wh @ sh_star
    d_ss = s_star16 - M_v @ sw_star

    if use_ft_rz:
        # Joint second moment of [s_w(t-1); x_t]: since E[x_t]=0, E_tot[s_w x_t^T] = Cx2_w!
        G = np.block([[np.eye(12), Cx2_w], [Cx2_w.T, Rx[0]]])
        Rhs = np.hstack([P12_w, Cx1])
        M_rz = linalg.solve(G, Rhs.T, assume_a='pos').T
        M_rz_s, M_rz_x = M_rz[:, :12], M_rz[:, 12:]
        E_rz_tot = P11_use - M_rz @ Rhs.T
        d_ss_rz = s_star16 - M_rz_s @ sw_star
    else:
        M_rz_s, M_rz_x = M_v, np.zeros((16, 8))
        E_rz_tot = E_v_tot
        d_ss_rz = d_ss

    VA_w = VA16 @ M_v
    VB_w = VB16 @ M_v
    SAr_mw, SAr_x = SA_r16 @ M_rz_s, SA_r16 @ M_rz_x
    SAz_mw, SAz_x = SA_z16 @ M_rz_s, SA_z16 @ M_rz_x
    SAn_mw = SA_n16 @ M_v
    SBr_mw, SBr_x = SB_r16 @ M_rz_s, SB_r16 @ M_rz_x
    SBz_mw, SBz_x = SB_z16 @ M_rz_s, SB_z16 @ M_rz_x
    SBn_mw = SB_n16 @ M_v

    # Assemble 44-unit GRU with ZERO static dc offsets!
    H = 44
    W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
    W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
    b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
    b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
    V_out = np.zeros((8, H)); c_out = np.zeros(8)

    b_ir[0:12] = 40.0
    b_iz[0:12] = -40.0
    W_in[0:12] = eps * Bw
    W_hn[0:12, 0:12] = Aw
    b_in[0:12] = eps * bw

    SA, SB = A["S"], B["S"]
    W_ir[12:28] = A["W_ir"][SA] + SAr_x
    W_iz[12:28] = A["W_iz"][SA] + SAz_x
    W_in[12:28] = A["W_in"][SA]
    W_hr[12:28, 0:12] = SAr_mw / eps
    W_hz[12:28, 0:12] = SAz_mw / eps
    W_hn[12:28, 0:12] = SAn_mw / eps
    W_hr[12:28, 12:28] = A["W_hr"][np.ix_(SA, SA)]
    W_hz[12:28, 12:28] = A["W_hz"][np.ix_(SA, SA)]
    W_hn[12:28, 12:28] = A["W_hn"][np.ix_(SA, SA)]
    b_ir[12:28], b_iz[12:28], b_in[12:28] = A["b_ir"][SA], A["b_iz"][SA], A["b_in"][SA]
    b_hr[12:28], b_hz[12:28], b_hn[12:28] = A["b_hr"][SA], A["b_hz"][SA], A["b_hn"][SA]

    W_ir[28:44] = B["W_ir"][SB] + SBr_x
    W_iz[28:44] = B["W_iz"][SB] + SBz_x
    W_in[28:44] = B["W_in"][SB]
    W_hr[28:44, 0:12] = SBr_mw / eps
    W_hz[28:44, 0:12] = SBz_mw / eps
    W_hn[28:44, 0:12] = SBn_mw / eps
    W_hr[28:44, 28:44] = B["W_hr"][np.ix_(SB, SB)]
    W_hz[28:44, 28:44] = B["W_hz"][np.ix_(SB, SB)]
    W_hn[28:44, 28:44] = B["W_hn"][np.ix_(SB, SB)]
    b_ir[28:44], b_iz[28:44], b_in[28:44] = B["b_ir"][SB], B["b_iz"][SB], B["b_in"][SB]
    b_hr[28:44], b_hz[28:44], b_hn[28:44] = B["b_hr"][SB], B["b_hz"][SB], B["b_hn"][SB]

    V_out[0:4, 0:12] = VA_w / eps
    V_out[0:4, 12:28] = A["V"][:, SA]
    c_out[0:4] = A["c"]

    V_out[4:8, 0:12] = VB_w / eps
    V_out[4:8, 28:44] = B["V"][:, SB]
    c_out[4:8] = B["c"]

    W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
    W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
    b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
    b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
    np.savez(filename, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out.astype(np.float64), c=c_out.astype(np.float64))

    # Print diagnostics!
    va_x = np.sqrt(max(np.trace(VA16 @ E_v_x @ VA16.T), 0.0))
    vb_x = np.sqrt(max(np.trace(VB16 @ E_v_x @ VB16.T), 0.0))
    va_b = np.sqrt(max(np.trace(VA16 @ E_v_b @ VA16.T), 0.0))
    vb_b = np.sqrt(max(np.trace(VB16 @ E_v_b @ VB16.T), 0.0))
    sa_ss = np.linalg.norm(CSA @ d_ss_rz)
    sb_ss = np.linalg.norm(CSB @ d_ss_rz)
    sa_tot = np.sqrt(max(np.trace(CSA_rz @ E_rz_tot @ CSA_rz.T) + np.trace(SA_n16 @ E_v_tot @ SA_n16.T), 0.0))
    sb_tot = np.sqrt(max(np.trace(CSB_rz @ E_rz_tot @ CSB_rz.T) + np.trace(SB_n16 @ E_v_tot @ SB_n16.T), 0.0))
    max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V_out).max(), np.abs(c_out).max())
    print(f"Saved {filename}: max_w={max_w:.1f} | VA(x={va_x:.4f},b={va_b:.4f}) VB(x={vb_x:.4f},b={vb_b:.4f}) | SA_tot={sa_tot:.4f}(ss_b={sa_ss:.4f}) SB_tot={sb_tot:.4f}(ss_b={sb_ss:.4f})")

# Candidate 1: BT including P11_b, zero dc!
build_zero_dc_gru(blks_bt, Bb_bt, bb_bt, use_ft_rz=True, eps=1e-4, w_ss=1.0, filename="/work/cand_bt12_b.npz")

# Candidate 2: Full analytic H2 optimization of (blks, Bh, bh) = 132 params on exact closed-form (x + b_1..256 + b_ss) objective!
ref_VA = np.trace(VA16 @ (P11_x + P11_b) @ VA16.T)
ref_VB = np.trace(VB16 @ (P11_x + P11_b) @ VB16.T)
ref_SAw = np.trace(CSA_w @ (P11_x + P11_b) @ CSA_w.T)
ref_SBw = np.trace(CSB_w @ (P11_x + P11_b) @ CSB_w.T)

W_v = (VA16.T @ VA16) / ref_VA + (VB16.T @ VB16) / ref_VB
W_rz = (SAr_w.T @ SAr_w + SAz_w.T @ SAz_w) / ref_SAw + (SBr_w.T @ SBr_w + SBz_w.T @ SBz_w) / ref_SBw
W_n  = (SAn_w.T @ SAn_w) / ref_SAw + (SBn_w.T @ SBn_w) / ref_SBw

w_ss_opt = 1.0
P11_use = P11_x + P11_b + w_ss_opt * P11_b_ss

def obj_h2_b(theta):
    blks = theta[:24].reshape(6, 2, 2)
    Bh = theta[24:120].reshape(12, 8)
    bh = theta[120:132]
    for k in range(6):
        M2 = blks[k]
        tr = M2[0,0] + M2[1,1]
        det = M2[0,0]*M2[1,1] - M2[0,1]*M2[1,0]
        disc = tr*tr - 4*det
        r = 0.5 * (abs(tr) + np.sqrt(disc)) if disc >= 0 else np.sqrt(max(det, 0.0))
        if r >= 0.992:
            return 1e6 + 1e4 * (r - 0.992)**2
    try:
        P12_x, P22_x, Cx2, P12_b, P22_b, sh_star = fast_covs_with_bias(blks, Bh, bh)
        P12_u = P12_x + P12_b + w_ss_opt * np.outer(s_star16, sh_star)
        P22_u = P22_x + P22_b + w_ss_opt * np.outer(sh_star, sh_star)
        M_v = linalg.solve(P22_u + 1e-14*np.eye(12), P12_u.T, assume_a='pos').T
        E_v = P11_use - M_v @ P12_u.T
        G = np.block([[P22_u + 1e-14*np.eye(12), Cx2], [Cx2.T, Rx[0]]])
        Rhs = np.hstack([P12_u, Cx1])
        M_rz = linalg.solve(G, Rhs.T, assume_a='pos').T
        E_rz = P11_use - M_rz @ Rhs.T
        # Emphasize S gates strongly (1.5x) since V is already < 1% while S drives nonlinear outputs!
        loss = np.trace((W_v + 1.5 * W_n) @ E_v) + 1.5 * np.trace(W_rz @ E_rz)
        return float(loss) if np.isfinite(loss) else 1e6
    except Exception:
        return 1e6

theta0 = np.concatenate([blks_bt.ravel(), Bb_bt.ravel(), bb_bt.ravel()])
print(f"\nH2+bias init loss = {obj_h2_b(theta0):.6f}")
res = optimize.minimize(obj_h2_b, theta0, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-12})
print(f"H2+bias opt done in {time.time()-t0:.2f}s: nit={res.nit}, nfev={res.nfev}, loss={res.fun:.6f}")
blks_opt = res.x[:24].reshape(6, 2, 2)
Bh_opt = res.x[24:120].reshape(12, 8)
bh_opt = res.x[120:132]
ev_opt = np.linalg.eigvals(linalg.block_diag(*blks_opt))
print("H2+bias opt eigs:", np.round(ev_opt[np.argsort(-np.abs(ev_opt))], 4))

build_zero_dc_gru(blks_opt, Bh_opt, bh_opt, use_ft_rz=True, eps=1e-4, w_ss=w_ss_opt, filename="/work/cand_h2_12_b.npz")
