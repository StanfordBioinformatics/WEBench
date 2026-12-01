# WHY: Implement exact analytic-gradient H2 model order reduction with KKT steady-state bias constraint (M @ sh_star = s_star16), early-transient P_b weighting, and physically scaled output-squared weights; verify gradient, converge L-BFGS-B, and build cand_kkt_rz.npz and cand_kkt_rzn.npz.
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
    for _ in range(steps):
        cols.append(cur); cur = Am @ cur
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

# Precompute A16 quantities
AB_Rx = np.zeros((49, 16, 8))
B_RxT = np.zeros((49, 16, 8))
A16t = np.eye(16)
for tau in range(49):
    AB_Rx[tau] = A16t @ B16 @ Rx[tau]
    B_RxT[tau] = B16 @ Rx[tau].T
    A16t = A16t @ A16
Q11 = AB_Rx[0] @ B16.T + sum(AB_Rx[t] @ B16.T + B16 @ AB_Rx[t].T for t in range(1, 49))
P11_x = linalg.solve_discrete_lyapunov(A16, Q11)
Cx1 = np.zeros((16, 8))
A16t = np.eye(16)
for k in range(48):
    Cx1 += A16t @ B16 @ Rx[k + 1]
    A16t = A16t @ A16

lam16, V16 = linalg.eig(A16)
V16_inv = linalg.inv(V16)
s_star16 = linalg.solve(np.eye(16) - A16, b16)
s_star16_e = V16_inv @ s_star16

# Helper for exact closed-form P11_b for horizon T_h (averaged over t=1..T_h)
def make_step_precomp(T_h):
    sum_A_e = ((lam16 - lam16**(T_h + 1)) / (1.0 - lam16)) * s_star16_e
    sum_A_r = (V16 @ sum_A_e).real
    p1 = lam16 * s_star16_e
    pTp1 = (lam16**(T_h + 1)) * s_star16_e
    # Compute P11_b for this T_h:
    R11_e = np.outer(p1, p1.conj()) - np.outer(pTp1, pTp1.conj())
    X11_e = R11_e / (1.0 - np.outer(lam16, lam16.conj()))
    X11 = (V16 @ X11_e @ V16.conj().T).real
    P11_b_T = (T_h * np.outer(s_star16, s_star16) - np.outer(sum_A_r, s_star16) - np.outer(s_star16, sum_A_r) + X11) / T_h
    return {"T": T_h, "sum_A": sum_A_r, "p1": p1, "pTp1": pTp1, "P11_b": P11_b_T}

# Combine t=1..256 (weight 1.0) and early transient t=1..20 (weight w_early=1.0)!
step_256 = make_step_precomp(256)
step_20  = make_step_precomp(20)
w_b256, w_b20 = 1.0, 1.0
P11_tot = P11_x + w_b256 * step_256["P11_b"] + w_b20 * step_20["P11_b"]

# Physically scaled output-squared weights!
# For each unit i in S: effective output gain g_i^2 = ||V_S[:, i]||^2 + ||V_S @ (0.25|Whr_SS| + 0.25|Whz_SS| + 0.5|Whn_SS|)_i||^2
# Wait: multiply by gate gains: r -> r0(1-r0)*1.2, z -> max(0.25, z0), n -> 0.7!
def physical_S_weights(M, U, Tmap):
    S, L = M["S"], M["L"]
    Sr = M["W_hr"][np.ix_(S, L)] @ U @ Tmap
    Sz = M["W_hz"][np.ix_(S, L)] @ U @ Tmap
    Sn = M["W_hn"][np.ix_(S, L)] @ U @ Tmap
    V_S = M["V"][:, S] # (4, 16)
    Whr_SS = M["W_hr"][np.ix_(S, S)]
    Whz_SS = M["W_hz"][np.ix_(S, S)]
    Whn_SS = M["W_hn"][np.ix_(S, S)]
    # 1-step direct + indirect sensitivity of y to dh_S (pure weight formula!)
    J1 = 0.25 * np.abs(Whr_SS) + 0.25 * np.abs(Whz_SS) + 0.5 * np.abs(Whn_SS)
    # Use Frobenius-like norm of direct + 1-step propagated output sensitivity
    g_dir = np.sum(V_S**2, axis=0)
    g_ind = np.sum((np.abs(V_S) @ J1)**2, axis=0) * 0.15
    g2 = g_dir + g_ind
    r0 = sig(M["b_ir"][S] + M["b_hr"][S])
    z0 = sig(M["b_iz"][S] + M["b_hz"][S])
    # Gate pre-activation to hidden-state sensitivity squared:
    # For r: (r0*(1-r0)*1.5)^2 ~ 0.14; for z: (0.25 + 0.5*z0)^2 ~ 0.1..0.55; for n: 0.65^2 = 0.42
    wr2 = g2 * (r0 * (1.0 - r0) * 1.5)**2
    wz2 = g2 * (0.25 + 0.5 * z0)**2
    wn2 = g2 * (0.65)**2
    return (Sr.T * wr2) @ Sr, (Sz.T * wz2) @ Sz, (Sn.T * wn2) @ Sn, wr2, wz2, wn2

W_SAr, W_SAz, W_SAn, wr2A, wz2A, wn2A = physical_S_weights(A, A["U"], np.eye(16))
W_SBr, W_SBz, W_SBn, wr2B, wz2B, wn2B = physical_S_weights(B, B["U"], T)

# Compare traces of each term in true output-squared units!
print("=== PHYSICAL OUTPUT-SQUARED WEIGHT TRACES (tr(W @ P11_x)) ===")
for nm, Wm in [("VA", VA16.T@VA16), ("VB", VB16.T@VB16), ("SAr", W_SAr), ("SAz", W_SAz), ("SAn", W_SAn), ("SBr", W_SBr), ("SBz", W_SBz), ("SBn", W_SBn)]:
    print(f"  {nm:4s}: tr(W P11_x)={np.trace(Wm @ P11_x):.4f}, tr(W P11_b)={np.trace(Wm @ step_256['P11_b']):.4f}")

# Notice: A's total output variance is ~3.5 and B's is ~4.1 -> roughly equal (weight A slightly higher by 4.1/3.5 ~ 1.15 or keep 1:1!)
# Actually let's use pure weight-derived physical output-squared matrices directly!
# Note: we can also parameterize a free 12x12 matrix Ah (144 params) + Bh (96) + bh (12) = 252 params!
# WAIT: With GENERAL 12x12 Ah (NOT restricted to 2x2 blocks!), writing the exact adjoint Lyapunov gradient is EVEN SIMPLER AND CLEANER!
# Let's check speed of 12x12 general Ah with Bartels-Stewart / eigenbasis!
# Actually, solving 16x12 Sylvester and 12x12 Lyapunov via Schur/eig takes only ~0.3ms in numpy!
# Even better: with general 12x12 Ah, we use exact matrix-level adjoint Lyapunov equations (15 lines of code, ZERO 2x2 indexing!).

# Let's implement forward + EXACT analytic gradient for GENERAL (Ah (12,12), Bh (12,8), bh (12,))!
# Wait: discrete Sylvester X = A1 X A2^T + Q can be solved via exact complex Schur of A1 (precomputed!) and A2!
# Even faster: scipy.linalg.solve_discrete_lyapunov for 12x12 takes 0.08ms! And for 16x12 Sylvester X - A16 X Ah^T = Q:
# Since A16 = V16 diag(lam16) V16^-1 is PRECOMPUTED, X_e = diag(lam16) X_e Ah^T + Q_e!
# If we Schur-decompose Ah ONCE per eval: Ah = Z S Z^H (complex Schur, 12x12 -> 0.05ms!),
# then for each of 16 rows i, x_i (I - lam_i S^H) = q_i is a 12x12 TRIANGULAR solve (12-step loop vectorized over all 16 rows simultaneously!!)!
# AND the SAME Schur decomposition of Ah solves:
#   - P12_x, X12_b256, X12_b20 (all 16x12 Sylv!)
#   - P22_x, X22_b256, X22_b20 (all 12x12 Lyap!)
#   - Adjoint Sylv for gP12_x, gX12_b256, gX12_b20!
#   - Adjoint Lyap for gP22_x, gX22_b256, gX22_b20!
# ALL IN ~1 MILLISECOND TOTAL!!

def solve_sylv_16x12_from_schur(Q_e, S, Z, lam_vec, transpose_S=False):
    """Solve X_e - diag(lam_vec) X_e Ah^T = Q_e (if not transpose_S) or X_e - diag(lam_vec) X_e Ah = Q_e (if transpose_S),
    where Ah = Z S Z^H (upper triangular S). Returns X_e (16, 12) complex."""
    # If Ah = Z S Z^H, then Ah^T = Ah^H (real Ah) = Z S^H Z^H.
    # For X_e - diag(lam) X_e (Z S^H Z^H) = Q_e: let Y = X_e Z, R = Q_e Z. Then Y - diag(lam) Y S^H = R.
    # Since S^H is LOWER triangular, (Y S^H)[:, j] = sum_{l>=j} Y[:, l] S^H[l, j] = sum_{l>=j} Y[:, l] conj(S[j, l]).
    # Solve j from 11 down to 0!
    if not transpose_S:
        R = Q_e @ Z
        Y = np.empty_like(R)
        Sc = S.conj()
        for j in range(11, -1, -1):
            rhs = R[:, j].copy()
            if j < 11:
                rhs += lam_vec * (Y[:, j+1:] @ Sc[j, j+1:])
            Y[:, j] = rhs / (1.0 - lam_vec * Sc[j, j])
        return Y @ Z.conj().T
    else:
        # X_e - diag(lam) X_e (Z S Z^H) = Q_e: let Y = X_e Z, R = Q_e Z. Then Y - diag(lam) Y S = R.
        # Since S is UPPER triangular, (Y S)[:, j] = sum_{l<=j} Y[:, l] S[l, j].
        # Solve j from 0 up to 11!
        R = Q_e @ Z
        Y = np.empty_like(R)
        for j in range(12):
            rhs = R[:, j].copy()
            if j > 0:
                rhs += lam_vec * (Y[:, :j] @ S[:j, j])
            Y[:, j] = rhs / (1.0 - lam_vec * S[j, j])
        return Y @ Z.conj().T

def solve_lyap_12x12_from_schur(Q, S, Z, transpose=False):
    """Solve X - Ah X Ah^T = Q (if not transpose) or X - Ah^T X Ah = Q (if transpose) using Ah = Z S Z^H."""
    # Note for real Ah: Ah^T = Ah^H = Z S^H Z^H.
    # Not transpose: Z^H X Z - S (Z^H X Z) S^H = Z^H Q Z. S is upper, S^H is lower -> i from 11..0, j from 11..0!
    # Transpose: Z^H X Z - S^H (Z^H X Z) S = Z^H Q Z. S^H is lower, S is upper -> i from 0..11, j from 0..11!
    R = Z.conj().T @ Q @ Z
    Y = np.zeros((12, 12), dtype=np.complex128)
    Sc = S.conj()
    if not transpose:
        for i in range(11, -1, -1):
            # Row i: Y[i, :] - sum_{k>=i} S[i,k] (Y[k, :] @ S^H) = R[i, :]
            # Compute row_off = sum_{k>i} S[i,k] (Y[k, :] @ S^H)
            if i < 11:
                row_off = (S[i, i+1:] @ Y[i+1:, :]) @ Sc.T
            else:
                row_off = 0.0
            rhs_row = R[i, :] + row_off
            sii = S[i, i]
            for j in range(11, -1, -1):
                val = rhs_row[j]
                if j < 11:
                    val += sii * (Y[i, j+1:] @ Sc[j, j+1:])
                Y[i, j] = val / (1.0 - sii * Sc[j, j])
    else:
        for i in range(12):
            if i > 0:
                row_off = (Sc[:i, i] @ Y[:i, :]) @ S
            else:
                row_off = 0.0
            rhs_row = R[i, :] + row_off
            sii = Sc[i, i]
            for j in range(12):
                val = rhs_row[j]
                if j > 0:
                    val += sii * (Y[i, :j] @ S[:j, j])
                Y[i, j] = val / (1.0 - sii * S[j, j])
    return (Z @ Y @ Z.conj().T).real

# Precompute A16 eigen-transformed terms
AB_Rx_e = np.einsum("ij,tjk->tik", V16_inv, AB_Rx)
B_RxT_e = np.einsum("ij,tjk->tik", V16_inv, B_RxT)
V16_T_e = V16.T # for adjoint of X = (V16 @ X_e).real: gX_e = V16.T @ gX (actually conj! Wait: Re(V16 X_e) -> d tr(gX^T Re(V16 X_e)) = Re tr((V16^T gX)^T X_e) -> careful with conj vs transpose!)
# Let's handle adjoint of real-part cleanly:
# If X = Re(V16 @ X_e), then <gX, X> = Re( sum_{ij} gX_{ij} (V16 X_e)_{ij} ) = Re( tr( (V16^T gX)^T X_e ) ).
# Wait: for A16 X_e_real: actually X_12 = A16 X_12 Ah^T + Q12 is a REAL equation!
# Its adjoint is G = A16^T G Ah + gX, which is ALSO a REAL equation!
# And A16^T = (V16^-1)^T diag(lam16) V16^T!
# So in eigenbasis of A16^T: let G_e = V16^T G, gX_e = V16^T gX -> G_e = diag(lam16) G_e Ah + gX_e, and G = Re((V16^-1)^T G_e)!!
# ZERO complex-conjugate ambiguity! Because A16^T = U_L diag(lam16) U_L^-1 with U_L = (V16^-1)^T, U_L^-1 = V16^T!!
V16_inv_T = V16_inv.T
V16_T = V16.T

def loss_and_grad(theta, W_v, W_rz, W_n, use_ft_rz=True, use_ft_n=False):
    Ah = theta[:144].reshape(12, 12)
    Bh = theta[144:240].reshape(12, 8)
    bh = theta[240:252]

    # Complex Schur of Ah (12x12)
    S, Z = linalg.schur(Ah, output='complex')
    eig_h = np.diag(S)
    max_r = np.max(np.abs(eig_h))
    if max_r >= 0.992:
        return 1e6 + 1e4 * (max_r - 0.992)**2, np.zeros_like(theta)

    # 1. Forward pass: powers Ah^tau Bh for tau = 0..48
    ABh = np.empty((49, 12, 8))
    ABh[0] = Bh
    for tau in range(1, 49):
        ABh[tau] = Ah @ ABh[tau - 1]

    Cx2 = np.einsum("tik,tkj->ij", ABh[:48], Rx[1:49])
    ABh_Rx = np.einsum("tik,tkj->tij", ABh, Rx[:49])
    T22 = np.einsum("tik,jk->ij", ABh_Rx[1:], Bh)
    Q22 = ABh_Rx[0] @ Bh.T + T22 + T22.T
    Q12_e = AB_Rx_e[0] @ Bh.T + np.einsum("tik,jk->ij", AB_Rx_e[1:], Bh) + np.einsum("tik,tjk->ij", B_RxT_e[1:], ABh[1:])

    P12_x = (V16 @ solve_sylv_16x12_from_schur(Q12_e, S, Z, lam16, transpose_S=False)).real
    P22_x = solve_lyap_12x12_from_schur(Q22, S, Z, transpose=False)

    # 2. Step-response forward pass for T=256 and T=20
    I12 = np.eye(12)
    ImA_inv = linalg.inv(I12 - Ah)
    sh_star = ImA_inv @ bh

    # Compute Ah^t for t = 21 and t = 257 (and save binary powers for exact matrix-power backprop!)
    # Even cleaner: compute sh_pow[t] = Ah^t sh_star via Ah_pows!
    # Wait: for backprop of y = A^k v, we can just store v_t = A^t v for t=0..257 (only 258 vectors of length 12!! Instantaneous!)
    sh_seq = np.empty((258, 12))
    sh_seq[0] = sh_star
    for t in range(1, 258):
        sh_seq[t] = Ah @ sh_seq[t - 1]
    # Look how clean! sum_{t=1}^T Ah^t sh_star = sum(sh_seq[1:T+1]), Ah^1 sh_star = sh_seq[1], Ah^{T+1} sh_star = sh_seq[T+1]!
    # That's 257 matvecs of size 12x12 (< 0.1ms!) and trivial exact backprop!
    def step_gram_fwd(sp):
        T_h = sp["T"]
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0)
        p1_h = sh_seq[1]
        pTp1_h = sh_seq[T_h + 1]
        R12_e = np.outer(sp["p1"], p1_h) - np.outer(sp["pTp1"], pTp1_h)
        X12 = (V16 @ solve_sylv_16x12_from_schur(R12_e, S, Z, lam16, transpose_S=False)).real
        R22 = np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h)
        X22 = solve_lyap_12x12_from_schur(R22, S, Z, transpose=False)
        P12_b = (T_h * np.outer(s_star16, sh_star) - np.outer(sp["sum_A"], sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h
        P22_b = (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h
        return P12_b, P22_b, X12, X22

    P12_b256, P22_b256, X12_256, X22_256 = step_gram_fwd(step_256)
    P12_b20,  P22_b20,  X12_20,  X22_20  = step_gram_fwd(step_20)

    P12 = P12_x + w_b256 * P12_b256 + w_b20 * P12_b20
    P22 = P22_x + w_b256 * P22_b256 + w_b20 * P22_b20
    P22_reg = P22 + 1e-15 * I12

    # 3. KKT-constrained optimal readouts & exact losses
    # 3a. State-only (for V, and for n if not use_ft_n)
    W_state = W_v + (0.0 if use_ft_n else W_n) + (0.0 if use_ft_rz else W_rz)
    W_ft    = (W_rz if use_ft_rz else np.zeros((16, 16))) + (W_n if use_ft_n else np.zeros((16, 16)))

    # Solve P22_reg^-1 for [P12^T, sh_star]
    P22_inv_rhs = linalg.solve(P22_reg, np.column_stack([P12.T, sh_star]), assume_a='pos')
    M0 = P22_inv_rhs[:, :16].T # (16, 12)
    v_s = P22_inv_rhs[:, 16]   # (12,)
    alpha_s = float(sh_star @ v_s)
    if alpha_s <= 1e-18:
        return 1e6, np.zeros_like(theta)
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
        G = np.block([[P22_reg, Cx2], [Cx2.T, Rx[0]]])
        R_mat = np.hstack([P12, Cx1])
        c0 = np.concatenate([sh_star, np.zeros(8)])
        G_inv_rhs = linalg.solve(G, np.column_stack([R_mat.T, c0]), assume_a='pos')
        Mft0 = G_inv_rhs[:, :16].T # (16, 20)
        v_ft = G_inv_rhs[:, 16]    # (20,)
        alpha_ft = float(c0 @ v_ft)
        if alpha_ft <= 1e-18:
            return 1e6, np.zeros_like(theta)
        delta_ft = s_star16 - Mft0 @ c0
        M_ft = Mft0 + np.outer(delta_ft, v_ft) / alpha_ft
        E_ft = P11_tot - Mft0 @ R_mat.T + np.outer(delta_ft, delta_ft) / alpha_ft
        loss_ft = float(np.trace(W_ft @ E_ft))

        M_fts = M_ft[:, :12]
        M_ftx = M_ft[:, 12:]
        gP12 += -2.0 * (W_ft @ M_fts)
        gP22 += M_fts.T @ W_ft @ M_fts
        gCx2 += 2.0 * (M_fts.T @ W_ft @ M_ftx)
        gsh_star += -(2.0 / alpha_ft) * (M_fts.T @ (W_ft @ delta_ft))

    loss = loss_s + loss_ft
    if not np.isfinite(loss):
        return 1e6, np.zeros_like(theta)

    # 4. Backprop through step_gram_fwd (for T=256 and T=20)
    gAh = np.zeros((12, 12))
    gBh = np.zeros((12, 8))
    gsh_seq = np.zeros((258, 12))

    def step_gram_bwd(sp, w_b, X12, X22):
        nonlocal gAh, gsh_star
        T_h = sp["T"]
        sc = w_b / T_h
        gP12_b = sc * gP12
        gP22_b = sc * gP22
        # From T_h * s_star16 sh_star^T - sum_A sh_star^T - s_star16 sum_sh^T + X12:
        gsh_star += T_h * (gP12_b.T @ s_star16) - (gP12_b.T @ sp["sum_A"])
        gsum_sh = -(gP12_b.T @ s_star16)
        # From T_h * sh_star sh_star^T - sum_sh sh_star^T - sh_star sum_sh^T + X22 (note gP22_b is symmetric):
        gsh_star += 2.0 * T_h * (gP22_b @ sh_star) - 2.0 * (gP22_b @ np.sum(sh_seq[1:T_h+1], axis=0))
        gsum_sh += -2.0 * (gP22_b @ sh_star)
        gsh_seq[1:T_h+1] += gsum_sh[None, :]

        # Adjoint of X12 = A16 X12 Ah^T + R12:
        # G12 = A16^T G12 Ah + gP12_b
        G12 = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12_b, S, Z, lam16, transpose_S=True)).real
        gAh += G12.T @ (A16 @ X12)
        # R12 = Re(V16 @ (p1 p1_h^T - pTp1 pTp1_h^T)) -> g_p1_h = G12^T @ Re(V16 p1)
        v_p1 = (V16 @ sp["p1"]).real
        v_pTp1 = (V16 @ sp["pTp1"]).real
        gsh_seq[1] += G12.T @ v_p1
        gsh_seq[T_h + 1] -= G12.T @ v_pTp1

        # Adjoint of X22 = Ah X22 Ah^T + R22:
        # G22 = Ah^T G22 Ah + gP22_b (symmetric!)
        G22 = solve_lyap_12x12_from_schur(gP22_b, S, Z, transpose=True)
        gAh += 2.0 * (G22 @ (Ah @ X22))
        gsh_seq[1] += 2.0 * (G22 @ sh_seq[1])
        gsh_seq[T_h + 1] -= 2.0 * (G22 @ sh_seq[T_h + 1])

    step_gram_bwd(step_256, w_b256, X12_256, X22_256)
    step_gram_bwd(step_20,  w_b20,  X12_20,  X22_20)

    # Backprop through sh_seq[t] = Ah @ sh_seq[t-1]
    g_cur = np.zeros(12)
    for t in range(257, 0, -1):
        g_cur += gsh_seq[t]
        gAh += np.outer(g_cur, sh_seq[t - 1])
        g_cur = Ah.T @ g_cur
    gsh_star += g_cur + gsh_seq[0]

    # Backprop through sh_star = (I - Ah)^-1 bh:
    # d sh_star = (I - Ah)^-1 (dAh sh_star + dbh)
    gbh = ImA_inv.T @ gsh_star
    gAh += np.outer(gbh, sh_star)

    # 5. Backprop through P12_x and P22_x
    G12_x = (V16_inv_T @ solve_sylv_16x12_from_schur(V16_T @ gP12, S, Z, lam16, transpose_S=True)).real
    gAh += G12_x.T @ (A16 @ P12_x)
    G22_x = solve_lyap_12x12_from_schur(gP22, S, Z, transpose=True)
    gAh += 2.0 * (G22_x @ (Ah @ P22_x))

    # Backprop through Q12, Q22, Cx2 to ABh[0..48] and Bh:
    # Q12 = AB_Rx[0] Bh^T + sum_{t=1..48} (AB_Rx[t] Bh^T + B_RxT[t] ABh[t]^T)
    gABh = np.zeros((49, 12, 8))
    sum_AB_Rx = np.sum(AB_Rx, axis=0) # (16, 8)
    gBh += G12_x.T @ sum_AB_Rx
    gABh[1:] += np.einsum("ji,tjk->tik", G12_x, B_RxT[1:])

    # Q22 = ABh[0] Rx[0] Bh^T + sum_{t=1..48} (ABh[t] Rx[t] Bh^T + Bh Rx[t]^T ABh[t]^T)
    # Since G22_x is symmetric: <G22_x, Q22> = <G22_x, Bh Rx[0] Bh^T> + 2 sum_{t=1..48} <G22_x, ABh[t] Rx[t] Bh^T>
    gBh += 2.0 * (G22_x @ Bh @ Rx[0])
    for tau in range(1, 49):
        gABh[tau] += 2.0 * (G22_x @ Bh @ Rx[tau].T)
        gBh += 2.0 * (G22_x @ ABh[tau] @ Rx[tau])

    # Cx2 = sum_{k=0..47} ABh[k] Rx[k+1]
    for k in range(48):
        gABh[k] += gCx2 @ Rx[k + 1].T

    # Backprop through ABh[tau] = Ah @ ABh[tau-1]
    g_ab = np.zeros((12, 8))
    for tau in range(48, 0, -1):
        g_ab += gABh[tau]
        gAh += g_ab @ ABh[tau - 1].T
        g_ab = Ah.T @ g_ab
    gBh += g_ab + gABh[0]

    grad = np.concatenate([gAh.ravel(), gBh.ravel(), gbh.ravel()])
    return loss, grad

# Initialize from Balanced Truncation on P11_tot with physical weights!
W_v = VA16.T @ VA16 + VB16.T @ VB16
W_rz = W_SAr + W_SAz + W_SBr + W_SBz
W_n = W_SAn + W_SBn

Q_phys = linalg.solve_discrete_lyapunov(A16.T, W_v + W_rz + W_n)
ep, Vp = linalg.eigh(P11_tot)
Rp = np.diag(np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
eq, Vq = linalg.eigh(Q_phys)
Lq = np.diag(np.sqrt(np.maximum(eq, 1e-30))) @ Vq.T
Ub, sb, Vbt = linalg.svd(Lq @ Rp.T)
sinv = 1.0 / np.sqrt(np.maximum(sb, 1e-30))
T_bal = Rp.T @ Vbt.T @ np.diag(sinv)
T_inv = np.diag(sinv) @ Ub.T @ Lq

A12_init = (T_inv @ A16 @ T_bal)[:12, :12]
B12_init = (T_inv @ B16)[:12]
b12_init = (T_inv @ b16)[:12]
theta0 = np.concatenate([A12_init.ravel(), B12_init.ravel(), b12_init.ravel()])

# VERIFY ANALYTIC GRADIENT AGAINST FINITE DIFFERENCES!
f0, g0 = loss_and_grad(theta0, W_v, W_rz, W_n, use_ft_rz=True, use_ft_n=False)
rng = np.random.default_rng(0)
check_idx = rng.choice(len(theta0), size=20, replace=False)
max_rel = 0.0
eps_fd = 1e-7
for idx in check_idx:
    tp = theta0.copy(); tp[idx] += eps_fd
    tm = theta0.copy(); tm[idx] -= eps_fd
    fp, _ = loss_and_grad(tp, W_v, W_rz, W_n, use_ft_rz=True, use_ft_n=False)
    fm, _ = loss_and_grad(tm, W_v, W_rz, W_n, use_ft_rz=True, use_ft_n=False)
    g_fd = (fp - fm) / (2 * eps_fd)
    rel = abs(g0[idx] - g_fd) / max(abs(g0[idx]), abs(g_fd), 1e-10)
    max_rel = max(max_rel, rel)
print(f"\n=== GRADIENT CHECK: f0={f0:.8f}, max_rel_err={max_rel:.2e} (elapsed {time.time()-t0:.2f}s) ===")
assert max_rel < 1e-5, f"Gradient mismatch: {max_rel}"

# Assemble KKT-exact 44-unit GRU and report full analytic metrics!
def assemble_kkt_gru(theta, use_ft_rz=True, use_ft_n=False, eps=1e-4, filename="/work/cand.npz"):
    Ah = theta[:144].reshape(12, 12)
    Bh = theta[144:240].reshape(12, 8)
    bh = theta[240:252]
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
        T_h = sp["T"]
        sum_sh = np.sum(sh_seq[1:T_h+1], axis=0)
        p1_h, pTp1_h = sh_seq[1], sh_seq[T_h + 1]
        X12 = (V16 @ solve_sylv_16x12_from_schur(np.outer(sp["p1"], p1_h) - np.outer(sp["pTp1"], pTp1_h), S, Z, lam16, False)).real
        X22 = solve_lyap_12x12_from_schur(np.outer(p1_h, p1_h) - np.outer(pTp1_h, pTp1_h), S, Z, False)
        return ((T_h * np.outer(s_star16, sh_star) - np.outer(sp["sum_A"], sh_star) - np.outer(s_star16, sum_sh) + X12) / T_h,
                (T_h * np.outer(sh_star, sh_star) - np.outer(sum_sh, sh_star) - np.outer(sh_star, sum_sh) + X22) / T_h)
    P12_b256, P22_b256 = sg(step_256)
    P12_b20,  P22_b20  = sg(step_20)
    P12 = P12_x + w_b256 * P12_b256 + w_b20 * P12_b20
    P22 = P22_x + w_b256 * P22_b256 + w_b20 * P22_b20

    # Whiten coordinates so P22_w = I_12!
    ep, Vp = linalg.eigh(P22)
    W_wh = np.diag(1.0 / np.sqrt(np.maximum(ep, 1e-30))) @ Vp.T
    W_un = Vp @ np.diag(np.sqrt(np.maximum(ep, 1e-30)))
    Aw, Bw, bw = W_wh @ Ah @ W_un, W_wh @ Bh, W_wh @ bh
    sw_star = W_wh @ sh_star
    P12_w = P12 @ W_wh.T
    Cx2_w = W_wh @ Cx2

    # KKT exact state-only M_s (with P22_w = I_12):
    delta_s = s_star16 - P12_w @ sw_star
    M_s = P12_w + np.outer(delta_s, sw_star) / (sw_star @ sw_star)
    # KKT exact feedthrough M_ft:
    if use_ft_rz or use_ft_n:
        G = np.block([[np.eye(12), Cx2_w], [Cx2_w.T, Rx[0]]])
        R_mat = np.hstack([P12_w, Cx1])
        c0 = np.concatenate([sw_star, np.zeros(8)])
        G_inv_rhs = linalg.solve(G, np.column_stack([R_mat.T, c0]), assume_a='pos')
        Mft0 = G_inv_rhs[:, :16].T
        v_ft = G_inv_rhs[:, 16]
        M_ft = Mft0 + np.outer(s_star16 - Mft0 @ c0, v_ft) / (c0 @ v_ft)
        M_fts, M_ftx = M_ft[:, :12], M_ft[:, 12:]
    else:
        M_fts, M_ftx = M_s, np.zeros((16, 8))

    # Verify exact KKT steady-state matching!
    kkt_err_s = np.linalg.norm(M_s @ sw_star - s_star16)
    kkt_err_ft = np.linalg.norm(M_fts @ sw_star - s_star16)

    # Readouts
    VA_w, VB_w = VA16 @ M_s, VB16 @ M_s
    M_rz_s, M_rz_x = (M_fts, M_ftx) if use_ft_rz else (M_s, np.zeros((16, 8)))
    M_n_s,  M_n_x  = (M_fts, M_ftx) if use_ft_n  else (M_s, np.zeros((16, 8)))

    SA, SB = A["S"], B["S"]
    r0A = sig(A["b_ir"][SA] + A["b_hr"][SA])
    r0B = sig(B["b_ir"][SB] + B["b_hr"][SB])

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
    W_in[12:28] = A["W_in"][SA] + (r0A[:, None] * (SA_n16 @ M_n_x))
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
    W_in[28:44] = B["W_in"][SB] + (r0B[:, None] * (SB_n16 @ M_n_x))
    W_hr[28:44, 0:12] = (SB_r16 @ M_rz_s) / eps
    W_hz[28:44, 0:12] = (SB_z16 @ M_rz_s) / eps
    W_hn[28:44, 0:12] = (SB_n16 @ M_n_s) / eps
    W_hr[28:44, 28:44] = B["W_hr"][np.ix_(SB, SB)]
    W_hz[28:44, 28:44] = B["W_hz"][np.ix_(SB, SB)]
    W_hn[28:44, 28:44] = B["W_hn"][np.ix_(SB, SB)]
    b_ir[28:44], b_iz[28:44], b_in[28:44] = B["b_ir"][SB], B["b_iz"][SB], B["b_in"][SB]
    b_hr[28:44], b_hz[28:44], b_hn[28:44] = B["b_hr"][SB], B["b_hz"][SB], B["b_hn"][SB]

    V_out[0:4, 0:12] = VA_w / eps; V_out[0:4, 12:28] = A["V"][:, SA]; c_out[0:4] = A["c"]
    V_out[4:8, 0:12] = VB_w / eps; V_out[4:8, 28:44] = B["V"][:, SB]; c_out[4:8] = B["c"]

    W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
    W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
    b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
    b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
    np.savez(filename, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out.astype(np.float64), c=c_out.astype(np.float64))

    # Analytic error breakdown (x-driven and b256 and b20 separately!)
    P22_xw = W_wh @ P22_x @ W_wh.T; P12_xw = P12_x @ W_wh.T
    E_s_x = P11_x - M_s @ P12_xw.T - P12_xw @ M_s.T + M_s @ P22_xw @ M_s.T
    P22_bw = W_wh @ P22_b256 @ W_wh.T; P12_bw = P12_b256 @ W_wh.T
    E_s_b = step_256["P11_b"] - M_s @ P12_bw.T - P12_bw @ M_s.T + M_s @ P22_bw @ M_s.T
    P22_b20w = W_wh @ P22_b20 @ W_wh.T; P12_b20w = P12_b20 @ W_wh.T
    E_s_b20 = step_20["P11_b"] - M_s @ P12_b20w.T - P12_b20w @ M_s.T + M_s @ P22_b20w @ M_s.T
    va_e = np.sqrt(np.diag(VA16 @ (E_s_x + E_s_b) @ VA16.T))
    vb_e = np.sqrt(np.diag(VB16 @ (E_s_x + E_s_b) @ VB16.T))
    max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(V_out).max())
    print(f"Saved {filename}: max_w={max_w:.1f}, kkt_err=({kkt_err_s:.1e},{kkt_err_ft:.1e})")
    print(f"  Analytic VA[0..3] rms={np.round(va_e, 5)} (tot={np.linalg.norm(va_e):.5f})")
    print(f"  Analytic VB[0..3] rms={np.round(vb_e, 5)} (tot={np.linalg.norm(vb_e):.5f})")
    print(f"  Analytic early(t=1..20) b-err: VA={np.sqrt(np.trace(VA16@E_s_b20@VA16.T)):.5f}, VB={np.sqrt(np.trace(VB16@E_s_b20@VB16.T)):.5f}")
    print(f"  Analytic S-gate weighted RMS: A_rz={np.sqrt(np.trace((W_SAr+W_SAz)@(E_s_x+E_s_b))):.5f} A_n={np.sqrt(np.trace(W_SAn@(E_s_x+E_s_b))):.5f} | B_rz={np.sqrt(np.trace((W_SBr+W_SBz)@(E_s_x+E_s_b))):.5f} B_n={np.sqrt(np.trace(W_SBn@(E_s_x+E_s_b))):.5f}")

# Run converged L-BFGS-B for BOTH cand_kkt_rz and cand_kkt_rzn!
for name, use_ft_n in [("cand_kkt_rz", False), ("cand_kkt_rzn", True)]:
    ts = time.time()
    res = optimize.minimize(
        loss_and_grad, theta0, args=(W_v, W_rz, W_n, True, use_ft_n),
        method="L-BFGS-B", jac=True, options={"maxiter": 600, "maxfun": 2000, "ftol": 1e-13, "gtol": 1e-9}
    )
    ev = np.linalg.eigvals(res.x[:144].reshape(12, 12))
    print(f"\n=== {name} OPT: nit={res.nit}, nfev={res.nfev}, time={time.time()-ts:.2f}s, loss={f0:.6f} -> {res.fun:.6f}, max|lam|={np.abs(ev).max():.4f} ===")
    print("  eigs:", np.round(ev[np.argsort(-np.abs(ev))], 4))
    assemble_kkt_gru(res.x, use_ft_rz=True, use_ft_n=use_ft_n, eps=1e-4, filename=f"/work/{name}.npz")
