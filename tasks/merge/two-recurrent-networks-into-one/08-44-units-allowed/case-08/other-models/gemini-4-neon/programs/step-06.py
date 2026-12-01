# WHY: Inspect per-output structure of V_A and V_B, verify the exact closed-form Lyapunov formula for input-law-colored H2 error, and compute H2-optimal 15->14 LTI reductions purely from weights and analytical input-law statistics.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, solve_sylvester, svd
from scipy.optimize import minimize

def extract_all(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    in_rz = np.linalg.norm(np.hstack([W_ir, W_hr, W_iz, W_hz]), axis=1)
    L = np.where(in_rz == 0)[0]
    N = np.where(in_rz > 0)[0]
    r_L = 1.0 / (1.0 + np.exp(-(b_ir[L] + b_hr[L])))
    z_L = 1.0 / (1.0 + np.exp(-(b_iz[L] + b_hz[L])))
    d_L = (1 - z_L) * (b_in[L] + r_L * b_hn[L])
    A_mat = np.diag(z_L) + np.diag((1 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_mat = np.diag(1 - z_L) @ W_in[L]
    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat,
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

def get_ctrl15(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    ev, U = np.linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:15]]
    return U, U.T @ s['A'] @ U, U.T @ s['B'], U.T @ s['d_L']

UA, A15, B15, d15 = get_ctrl15(sA)
UB, AB15, BB15, dB15 = get_ctrl15(sB)

def krylov(A, B, steps=20):
    cols, cur = [], B.copy()
    for _ in range(steps):
        cols.append(cur); cur = A @ cur
    return np.hstack(cols)

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, d15[:, None]]), 20))

U_B_in_A = UB @ T_AtoB
CV_A, Cr_A, Cz_A, Cn_A = sA['C_V'] @ UA, sA['C_r'] @ UA, sA['C_z'] @ UA, sA['C_n'] @ UA
CV_B, Cr_B, Cz_B, Cn_B = sB['C_V'] @ U_B_in_A, sB['C_r'] @ U_B_in_A, sB['C_z'] @ U_B_in_A, sB['C_n'] @ U_B_in_A

# Analytical Rx[0..48]
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.array([np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L for tau in range(49)])
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))
P_mc = np.array([[23/24, 1/72, 1/72, 1/72], [23/24, 1/72, 1/72, 1/72], [0, 1, 0, 0], [0, 0, 1, 0]])
ev_mc, evec_mc = np.linalg.eig(P_mc.T)
pi = np.real(evec_mc[:, np.argmin(np.abs(ev_mc - 1.0))]); pi /= pi.sum()
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
cov_67 = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])
p_same_67 = [pi[1]+pi[2]+pi[3], pi[2]+pi[3], pi[3]]

Rx = np.zeros((49, 8, 8))
for tau in range(49):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    if tau < 3:
        Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67

# Exact closed-form Lyapunov / Sylvester solver for colored input with Rx[0..48]:
# Sigma_11 - A1 Sigma_11 A1^T = M11
# Sigma_12 - A1 Sigma_12 A2^T = M12  (note: solve_sylvester solves A X + X B = Q;
#   Wait: discrete Sylvester X - A1 X A2^T = M12 can be solved by vectorized linear system or Kronecker or Bartels-Stewart,
#   or even faster: Schur decomposition of A1 and A2! For 15x14, solve_discrete_lyapunov on 29x29 takes <0.5ms!)
def compute_M_block(A1, B1, A2, B2):
    # M12 = B1 Rx[0] B2^T + sum_{tau=1}^{47} (A1^tau B1 Rx[tau] B2^T + B1 Rx[tau]^T B2^T (A2^T)^tau)
    M = B1 @ Rx[0] @ B2.T
    A1_pow = np.eye(A1.shape[0])
    A2_pow = np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T # Rx[tau] is symmetric!
    return M

# Verify against explicit sum on A15!
M11 = compute_M_block(A15, B15, A15, B15)
Sig11 = solve_discrete_lyapunov(A15, M11)
Sig11 = 0.5 * (Sig11 + Sig11.T)

# Verify vs explicit 600-lag sum
AkB = np.zeros((600, 15, 8))
Ak = np.eye(15)
for k in range(600):
    AkB[k] = Ak @ B15; Ak = Ak @ A15
Sig11_ref = np.zeros((15, 15))
for k in range(600):
    for l in range(max(0, k-47), min(600, k+48)):
        Sig11_ref += AkB[k] @ Rx[abs(k-l)] @ AkB[l].T
print("Verification ||Sig11 - Sig11_ref|| / ||Sig11||:", np.linalg.norm(Sig11 - Sig11_ref) / np.linalg.norm(Sig11))

# Per-output breakdown of V_A and V_B!
print("\n=== Per-output RMS of linear part vs ||V_N row|| ===")
for name, CV, VN in [('A', CV_A, sA['V_N']), ('B', CV_B, sB['V_N'])]:
    rms_L = np.sqrt(np.diag(CV @ Sig11 @ CV.T))
    vN_norm = np.linalg.norm(VN, axis=1)
    for k in range(4):
        print(f"  {name} out {k}: linear_RMS={rms_L[k]:.4f}, ||V_N[{k}]||={vN_norm[k]:.4f}")

# Precompute h_d_full(t) - h_inf for t=1..256 (deterministic transient from d15!)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
# Exact sum_{t=1}^{256} (A15^t h_inf)(A15^t h_inf)^T / 256:
# Note: h_d(t) - h_inf = -A15^t h_inf (for t=1..256).
hd15_trans = np.zeros((256, 15))
v = -h_inf_15.copy()
for t in range(256):
    v = A15 @ v
    hd15_trans[t] = v

# Wait: what about finite-horizon vs stationary covariance? Stationary is exact for F_j and very close for E_j!
# Let's include BOTH stationary x-part (Sig11) AND transient d-part (hd15_trans^T hd15_trans / 256)!
# Let's first build a fast exact solver for joint covariance given (A_r, B_r, d_r) with optimal C_r!
# Even better: pre-transform A15 into a well-conditioned Cov-Balanced basis!
C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def get_cov_bal_init(weights_8, r=14):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    P = Sig11 + np.outer(h_inf_15, h_inf_15)
    Q = solve_discrete_lyapunov(A15.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ab, Bb, db = T @ A15 @ T_inv, T @ B15, T @ d15
    Cbs = [C @ T_inv for C in C_all_blocks]
    return Ab[:r, :r], Bb[:r], db[:r], [Cb[:, :r] for Cb in Cbs], s

# Solve joint covariance [Sig11, Sig12; Sig12^T, Sig22] for (A_r, B_r, d_r)
# Note: we can use discrete Lyapunov on 29x29 OR Schur decomposition of A15!
# Actually, let's check speed of 29x29 solve_discrete_lyapunov!
import time
Ar0, Br0, dr0, _, _ = get_cov_bal_init([5, 5, 1, 1, 1, 1, 1, 1], 14)

def solve_joint_cov(Ar, Br, dr, include_d_transient=True):
    # Check stability first
    if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.999:
        return None
    n1, n2 = 15, Ar.shape[0]
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    MJ = compute_M_block(AJ, BJ, AJ, BJ)
    SJ = solve_discrete_lyapunov(AJ, MJ)
    SJ = 0.5 * (SJ + SJ.T)
    S11, S12, S22 = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    if include_d_transient:
        h_inf_r = np.linalg.solve(np.eye(n2) - Ar, dr)
        hdr_trans = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr_trans[t] = v
        S11 = S11 + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12 + (hd15_trans.T @ hdr_trans) / 256.0
        S22 = S22 + (hdr_trans.T @ hdr_trans) / 256.0
    return S11, S12, S22

t0 = time.time()
S11, S12, S22 = solve_joint_cov(Ar0, Br0, dr0)
print(f"\nSingle joint cov solve time: {(time.time()-t0)*1000:.2f} ms")

# Check optimal C* for the Cov-BT initialization BEFORE even optimizing (A_r, B_r, d_r)!
def report_errors(Ar, Br, dr, label=""):
    res = solve_joint_cov(Ar, Br, dr, True)
    S11, S12, S22 = res
    # Optimal C_k* = C_k @ S12 @ inv(S22)
    P_proj = S12 @ np.linalg.solve(S22, S12.T)  # S12 S22^{-1} S12^T
    Err_cov = S11 - P_proj
    Err_cov = 0.5 * (Err_cov + Err_cov.T)
    print(f"\n=== Exact Analytical H2 Errors (with optimal C*): {label} ===")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err_cov @ C.T)
        den = np.trace(C @ S11 @ C.T)
        print(f"  {name:6s}: rel_err = {np.sqrt(max(num,0)/den):.5f}  (abs_rms = {np.sqrt(max(num,0)):.5f} / {np.sqrt(den):.4f})")
    return Err_cov

report_errors(Ar0, Br0, dr0, "Cov-BT init + optimal C* (no A/B opt yet)")

# Also check pure-white-noise BT init + optimal C*!
# Now optimize (A_r, B_r, d_r) to minimize weighted trace(C_w @ (S11 - S12 S22^{-1} S12^T) @ C_w^T)!
# Notice: to eliminate gauge redundancy (14x14 similarity transform has 196 redundant DOF!),
# or simply run L-BFGS-B with finite-diff or exact analytic gradient!
# Wait: with 14x14 + 14x8 + 14 = 322 params, finite diff would be slow; WITH ANALYTIC GRADIENT or REAL-SCHUR / MODAL parameterization (only 14 + 14*8 + 14 = 140 params!!):
# WAIT A SECOND! A generic 14x14 real matrix is diagonalizable in real 2x2 / 1x1 block-diagonal form!
# Look at the 15 eigenvalues of A15: 7 real + 4 complex pairs = 15!
# In real block-diagonal modal form (e.g. 6 real + 4 complex pairs = 14 dims, OR 8 real + 3 complex pairs = 14 dims),
# A_r has ONLY 14 parameters!! (1 per real pole, 2 per complex pair [a, b; -b, a]!)
# Plus B_r (14x8 = 112) and d_r (14) — wait: each real mode has 1 scale DOF and each complex pair has 2 scale/phase DOFs, so even cleaner!
# Wait: with ONLY 140 parameters (actually let's check if modal form loses anything — any non-defective matrix is exact in modal form!),
# AND we can compute the EXACT gradient or use fast BFGS! Wait: let's test BOTH real-modal parameterization AND check how fast Powell/BFGS/Nelder-Mead or analytic gradient is!
# Actually, let's compute the EXACT analytic gradient of J(A_r, B_r, d_r) — it's just 2 adjoint Lyapunov equations!!

def optimize_h2(weights_8, Ar_init, Br_init, dr_init, maxiter=200, label=""):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw  # (15, 15) symmetric PSD!

    # Parameterize Ar in real block-diagonal form from eigendecomposition of Ar_init!
    # Wait: let's first check eigenvalues of Ar_init!
    evals_init = np.linalg.eigvals(Ar_init)
    # Use full (Ar, Br, dr) with EXACT analytic gradient via adjoint Sylvester/Lyapunov!
    # Let's derive exact gradient of J = tr(W_mat @ (S11 - S12 S22^{-1} S12^T)):
    # Let K = S12 @ S22^{-1} (15 x 14).
    # dJ = tr(W_mat @ (-dS12 K^T - K dS12^T + K dS22 K^T))
    #    = -2 tr(K^T W_mat dS12) + tr(K^T W_mat K dS22)
    # Wait: let G12 = -2 W_mat K (15 x 14) and G22 = K^T W_mat K (14 x 14, symmetric).
    # Then dJ = <G12, dS12> + <G22, dS22> (Frobenius inner product)!
    # Since S12 - A15 S12 Ar^T = M12 + (hd15^T hdr)/256,
    # and S22 - Ar S22 Ar^T = M22 + (hdr^T hdr)/256:
    # Let's solve the adjoint equations:
    #   L12 - A15^T L12 Ar = G12   (for stationary part of S12)
    #   L22 - Ar^T L22 Ar = G22    (for stationary part of S22)
    # Wait: discrete Sylvester X - A1 X A2 = G can be solved in 1 line using Kronecker or Schur!
    # For 15x14, solve_discrete_lyapunov on block matrix or scipy's solve_sylvester?
    # Note: for Ar_init (14x14), let's write a tiny 10-line real-Schur discrete Sylvester solver! It's ~0.05ms!
    from scipy.linalg import schur

    T1, Z1 = schur(A15, output='real')  # A15 = Z1 T1 Z1^T
    T1T, Z1T = schur(A15.T, output='real')

    def solve_disc_sylv(A, B, Q):
        # Solve X - A X B = Q, where A is (m,m), B is (n,n)
        # Via Kronecker for tiny (15x14 = 210x210): wait, 210x210 LU takes 0.3ms!
        # Even faster: real Schur of B! Let's use Kronecker or Schur - check timing!
        m, n = Q.shape
        # Using real Schur of A and B:
        # Actually for 15x14, let's transform A -> T1 (precomputed!) and B -> T2:
        # Let's just use block-29x29? No, solve_discrete_lyapunov solves X - A X A^T = Q, which handles both S12 and S22 at once!
        pass

    # Look how clean: block 29x29 adjoint Lyapunov solves BOTH L12 and L22 at once!
    # Wait: for AJ = blkdiag(A15, Ar), the adjoint is LJ - AJ^T LJ AJ = GJ where GJ = [[0, G12/2], [G12^T/2, G22]]!
    # CHECK THAT:
    #   LJ_12 - A15^T LJ_12 Ar = G12/2  =>  2 * LJ_12 = L12!!
    #   LJ_22 - Ar^T LJ_22 Ar = G22     =>  LJ_22 = L22!!
    # YES!! ONE call to solve_discrete_lyapunov(AJ.T, GJ) gives BOTH adjoints simultaneously!!

    n1, n2 = 15, Ar_init.shape[0]
    # Precompute A15^tau @ B15 @ Rx[tau] for tau=0..47
    A15_B_Rx = [None] * 48
    A15_pow = np.eye(n1)
    for tau in range(48):
        A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
        A15_pow = A15_pow @ A15
    B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        # Stability barrier
        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

        # Forward: compute M12, M22 and solve joint Lyapunov
        Ar_pows = [np.eye(n2)]
        for tau in range(1, 48):
            Ar_pows.append(Ar_pows[-1] @ Ar)

        M12 = B15_Rx[0] @ Br.T
        M22 = Br @ Rx[0] @ Br.T
        for tau in range(1, 48):
            Br_Rx_t = Br @ Rx[tau]
            M12 += A15_B_Rx[tau] @ Br.T + (B15_Rx[tau] @ Br.T) @ Ar_pows[tau].T
            term = Ar_pows[tau] @ Br_Rx_t @ Br.T
            M22 += term + term.T

        AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
        MJ = np.block([[M11, M12], [M12.T, M22]])
        SJ = solve_discrete_lyapunov(AJ, MJ)
        SJ = 0.5 * (SJ + SJ.T)
        S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

        # Transient d part
        I_minus_Ar = np.eye(n2) - Ar
        h_inf_r = np.linalg.solve(I_minus_Ar, dr)
        hdr = np.zeros((256, n2))
        v = -h_inf_r.copy()
        for t in range(256):
            v = Ar @ v
            hdr[t] = v

        S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
        S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        # Regularize tiny negative eigenvalues if any
        K = np.linalg.solve(S22, S12.T).T  # S12 @ S22^{-1} (15 x 14)
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        # Gradients wrt S12 and S22:
        G12 = -2.0 * W_mat @ K          # (15, 14)
        G22 = K.T @ W_mat @ K           # (14, 14) sym

        # Adjoint Lyapunov for stationary part:
        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]        # satisfies L12 - A15^T L12 Ar = G12
        L22 = LJ[n1:, n1:]              # satisfies L22 - Ar^T L22 Ar = G22

        # From S12 - A15 S12 Ar^T = M12:
        # d(S12 - A15 S12 Ar^T) = dM12 => <L12, dM12 + A15 S12 dAr^T>
        # <L12, A15 S12 dAr^T> = <L12^T A15 S12, dAr>
        gAr = L12.T @ A15 @ S12_x
        # From S22 - Ar S22 Ar^T = M22:
        # <L22, dM22 + dAr S22 Ar^T + Ar S22 dAr^T> = <L22, dM22> + 2 <L22 Ar S22, dAr>
        gAr += 2.0 * L22 @ Ar @ S22_x

        # Gradient from M12 and M22 wrt Br and Ar!
        # M12 = sum_{tau=0}^{47} A15_B_Rx[tau] Br^T + sum_{tau=1}^{47} B15_Rx[tau] Br^T (Ar^tau)^T
        # Wait: tau=0 is in first term only!
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        # Let's accumulate gradients wrt Ar_pows[tau] into P_adj[tau]!
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            # <L12, A15_B_Rx[tau] dBr^T> -> dBr += L12^T A15_B_Rx[tau]
            gBr += L12.T @ A15_B_Rx[tau]
            # <L12, B15_Rx[tau] dBr^T (Ar^tau)^T> = <(Ar^tau)^T L12^T B15_Rx[tau], dBr>
            #   and wrt Ar^tau: <L12^T B15_Rx[tau] Br^T, d(Ar^tau)> -> wait:
            #   tr(L12^T B15_Rx Br^T (dP)^T) = tr((dP)^T L12^T B15_Rx Br^T) = <L12^T B15_Rx Br^T, dP>
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            # M22 term: P Br Rx Br^T + Br Rx Br^T P^T (L22 is symmetric!)
            # <L22, d(P Br Rx Br^T + sym)> = 2 <L22, dP Br Rx Br^T + P dBr Rx Br^T + P Br Rx dBr^T>
            #   wrt P: 2 L22 Br Rx Br^T
            #   wrt Br: 2 (P^T L22 Br Rx + L22 P Br Rx)   (since Rx is symmetric!)
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        # Backprop P_adj[tau] through Ar_pows[tau] = Ar_pows[tau-1] @ Ar!
        # For tau = 47 down to 1: P_tau = P_{tau-1} @ Ar => dAr += P_{tau-1}^T @ grad_P_tau, grad_P_{tau-1} += grad_P_tau @ Ar^T
        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        # Backprop transient d part:
        # S12 += hd15^T hdr / 256, S22 += hdr^T hdr / 256
        # dJ_d = <G12, hd15^T dhdr>/256 + 2 <G22, hdr^T dhdr>/256
        # => dJ / dhdr = (hd15 @ G12 + 2 * hdr @ G22) / 256   shape (256, n2)
        g_hdr = (hd15_trans @ G12 + 2.0 * hdr @ G22) / 256.0
        # Forward was: v_0 = -h_inf_r; v_t = Ar @ v_{t-1} for t=1..256 (stored at hdr[t-1])
        gv = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            v_prev = hdr[t - 1] if t > 0 else -h_inf_r
            gAr += np.outer(gv, v_prev)
            gv = Ar.T @ gv
        # v_0 = -h_inf_r => g_h_inf = -gv
        g_h_inf = -gv
        # (I - Ar) h_inf_r = dr => (I - Ar) dh_inf - dAr h_inf = ddr
        # => dh_inf = (I - Ar)^{-1} (ddr + dAr h_inf)
        # => gdr = (I - Ar)^{-T} g_h_inf,  gAr += outer(gdr, h_inf_r)
        gdr = np.linalg.solve(I_minus_Ar.T, g_h_inf)
        gAr += np.outer(gdr, h_inf_r)

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([Ar_init.ravel(), Br_init.ravel(), dr_init.ravel()])
    # Quick gradient check on 5 random directions!
    f0, g0 = obj_and_grad(x0)
    rng = np.random.default_rng(0)
    max_gerr = 0.0
    for _ in range(3):
        d = rng.standard_normal(len(x0))
        d /= np.linalg.norm(d)
        eps = 1e-7
        fp, _ = obj_and_grad(x0 + eps * d)
        fm, _ = obj_and_grad(x0 - eps * d)
        fd = (fp - fm) / (2 * eps)
        an = float(np.dot(g0, d))
        max_gerr = max(max_gerr, abs(fd - an) / max(abs(an), 1e-12))
    print(f"\n[{label}] Grad check rel err: {max_gerr:.2e}, init J={f0:.6e}")

    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B', options={'maxiter': maxiter, 'ftol': 1e-14, 'gtol': 1e-10})
    print(f"[{label}] Opt finished: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e}")
    xf = res.x
    Ar_opt = xf[:n2*n2].reshape(n2, n2)
    Br_opt = xf[n2*n2:n2*n2+n2*8].reshape(n2, 8)
    dr_opt = xf[n2*n2+n2*8:]
    print(f"  max |eig(Ar_opt)| = {np.max(np.abs(np.linalg.eigvals(Ar_opt))):.6f}")
    report_errors(Ar_opt, Br_opt, dr_opt, label)
    return Ar_opt, Br_opt, dr_opt

# Test 1: Balanced weights favoring CV_A, CV_B and gates
w1 = [5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
Ar_i, Br_i, dr_i, _, _ = get_cov_bal_init(w1, 14)
optimize_h2(w1, Ar_i, Br_i, dr_i, maxiter=250, label="H2-opt w=[5,5,1..1]")

# Test 2: Equal relative weights (normalize each block by its own RMS!)
rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w2 = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i2, Br_i2, dr_i2, _, _ = get_cov_bal_init(w2, 14)
optimize_h2(w2, Ar_i2, Br_i2, dr_i2, maxiter=250, label="H2-opt rel-normalized w_V=2, w_g=1")
