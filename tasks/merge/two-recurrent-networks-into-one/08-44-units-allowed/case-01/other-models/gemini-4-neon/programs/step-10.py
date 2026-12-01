# WHY: Test closed-form optimal readout projection, optimal zero-cost x_t feedthrough into S, and analytic Lyapunov H2 optimization of (A_hat, B_hat, b_hat) for m=12 reduction of the 16D shared LTI system using only weights and the closed-form input law R_x(tau).
import numpy as np
from scipy import linalg, optimize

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

# Analytic input law autocorrelation R_x(tau) for tau = 0..48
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

# Note: E[s(t-1) x_t^T] = sum_{k=0}^{47} A^k B Rx[k+1]
def cross_cov_sx(Am, Bm):
    """Exact steady-state E[s(t-1) x_t^T] for s(t) = Am s(t-1) + Bm x_t."""
    n = Am.shape[0]
    C = np.zeros((n, 8))
    Ak = np.eye(n)
    for k in range(48):
        C += Ak @ Bm @ Rx[k + 1]
        Ak = Ak @ Am
    return C

def joint_covs(Ah, Bh):
    """Return P11 (16x16), P12 (16xm), P22 (mxm), Cx1 (16x8 = E[s(t-1)x_t^T]), Cx2 (mx8 = E[sh(t-1)x_t^T])."""
    m = Ah.shape[0]
    # Solve P11 once, and Sylvester for P12, Lyapunov for P22!
    # For colored input with finite lag 48:
    # P_ab = sum_{k>=0} A_a^k Q_ab (A_b^k)^T where
    # Q_ab = B_a Rx[0] B_b^T + sum_{tau=1}^{48} (A_a^tau B_a Rx[tau] B_b^T + B_a Rx[tau]^T B_b^T (A_b^tau)^T)
    def drive(Aa, Ba, Ab, Bb):
        Q = Ba @ Rx[0] @ Bb.T
        Aat = np.eye(Aa.shape[0])
        Abt = np.eye(Ab.shape[0])
        for tau in range(1, 49):
            Aat = Aat @ Aa
            Abt = Abt @ Ab
            Q += Aat @ Ba @ Rx[tau] @ Bb.T + Ba @ Rx[tau].T @ Bb.T @ Abt.T
        return Q
    Q11 = drive(A16, B16, A16, B16)
    Q22 = drive(Ah, Bh, Ah, Bh)
    Q12 = drive(A16, B16, Ah, Bh)
    P11 = linalg.solve_discrete_lyapunov(A16, Q11)
    P22 = linalg.solve_discrete_lyapunov(Ah, Q22)
    # Solve P12 = A16 P12 Ah^T + Q12 via Kronecker or Bartels-Stewart?
    # Note: discrete Sylvester X - A X B = Q can be solved via block discrete Lyapunov on blkdiag(A16, Ah)!
    # Even faster: Schur decomposition of A16 and Ah! Or just solve_discrete_lyapunov on (16+m)x(16+m) (only 28x28 -> 0.1 ms!)
    A_blk = linalg.block_diag(A16, Ah)
    Q_blk = np.block([[Q11, Q12], [Q12.T, Q22]])
    P_blk = linalg.solve_discrete_lyapunov(A_blk, Q_blk)
    P12 = P_blk[:16, 16:]
    P22 = P_blk[16:, 16:]
    Cx1 = cross_cov_sx(A16, B16)
    Cx2 = cross_cov_sx(Ah, Bh)
    return P11, P12, P22, Cx1, Cx2

# Helper to compute exact analytic MSEs for optimal C_hat (with and without D*x_t feedthrough for S)
def eval_opt_readouts(Ah, Bh, use_feedthrough=False):
    P11, P12, P22, Cx1, Cx2 = joint_covs(Ah, Bh)
    # Optimal C_hat for V (no x_t feedthrough possible in y = V h + c):
    # M_v = P12 @ inv(P22) -> C_hat = C @ M_v, residual cov = P11 - P12 P22^-1 P12^T
    M_v = linalg.solve(P22, P12.T, assume_a='pos').T # (16, m)
    E_v = P11 - M_v @ P12.T # (16, 16) residual state cov for V

    if use_feedthrough:
        # For S: predict s(t-1) from [sh(t-1); x_t], joint cov is [[P22, Cx2], [Cx2^T, Rx[0]]]
        G = np.block([[P22, Cx2], [Cx2.T, Rx[0]]])
        Rhs = np.hstack([P12, Cx1]) # (16, m+8)
        M_s = linalg.solve(G, Rhs.T, assume_a='pos').T # (16, m+8)
        E_s = P11 - M_s @ Rhs.T
    else:
        M_s = M_v
        E_s = E_v

    def rms_and_rel(C, E):
        err = max(np.trace(C @ E @ C.T), 0.0)
        ref = np.trace(C @ P11 @ C.T)
        return np.sqrt(err), np.sqrt(err / ref)

    return {
        "VA": rms_and_rel(VA16, E_v),
        "VB": rms_and_rel(VB16, E_v),
        "SA": rms_and_rel(CSA, E_s),
        "SB": rms_and_rel(CSB, E_s),
        "E_v": E_v, "E_s": E_s, "M_v": M_v, "M_s": M_s, "P11": P11,
    }

# Weight-space sensitivity for each row of CSA and CSB:
# Derivative of r and z is <= 0.25 (use sig'(b)), derivative of n is ~ 1.
# Also scale each S unit i by ||V[:, i]|| + 0.5*||W_SS[:, i]||? Wait: let's keep it simple and clean first!
# Wait: for unit i in S, if z_i is close to 1 (like u23, u54 with b_z ~ +1.9), steady-state gain of n is 1, and gain of z is (1-z)*z / (1-z) = z!
# Let's check both uniform gate-derivative weighting (0.25 for r,z, 1.0 for n) and output-norm weighting.
CSA_sc = np.vstack([0.25 * SA_r16, 0.25 * SA_z16, 1.0 * SA_n16])
CSB_sc = np.vstack([0.25 * SB_r16, 0.25 * SB_z16, 1.0 * SB_n16])
P11_ref = joint_covs(A16, B16)[0]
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

print("=== STEP 1: BT + OPTIMAL READOUT C* (with and without x_t feedthrough into S) at m=12 ===")
for w_S in [0.05, 0.2, 0.5, 1.0]:
    T_bal, T_inv, _ = balanced_transform(P11_ref, Q_V + w_S * Q_S_sc)
    Ab = T_inv @ A16 @ T_bal
    Bb = T_inv @ B16
    A12_bt, B12_bt = Ab[:12, :12], Bb[:12]
    r0 = eval_opt_readouts(A12_bt, B12_bt, use_feedthrough=False)
    r1 = eval_opt_readouts(A12_bt, B12_bt, use_feedthrough=True)
    print(f"  w_S={w_S:4.2f} C* only     : VA={r0['VA'][0]:.4f}({r0['VA'][1]:.3%}) VB={r0['VB'][0]:.4f}({r0['VB'][1]:.3%}) | SA={r0['SA'][0]:.4f}({r0['SA'][1]:.2%}) SB={r0['SB'][0]:.4f}({r0['SB'][1]:.2%})")
    print(f"  w_S={w_S:4.2f} C* + D_x->S : VA={r1['VA'][0]:.4f}({r1['VA'][1]:.3%}) VB={r1['VB'][0]:.4f}({r1['VB'][1]:.3%}) | SA={r1['SA'][0]:.4f}({r1['SA'][1]:.2%}) SB={r1['SB'][0]:.4f}({r1['SB'][1]:.2%})")

# STEP 2: Analytic H2-optimal (A_hat, B_hat) optimization on the PURE WEIGHT + ANALYTIC R_x(tau) objective!
# Parameterize A_hat (12x12) in real modal / block-diagonal 2x2 or free 12x12?
# Wait: ANY real stable 12x12 matrix (with generic eigenvalues) is similar to a block-diagonal matrix of 2x2 blocks (or 1x1 + 2x2 blocks)!
# That has ONLY 2*12 = 24 parameters for A_hat (wait: 6 blocks of 2x2 with form [[a, b], [-b, a]] or [[a, b], [c, d]] -> only 12-18 params for A!) plus 12*8 = 96 params for B_hat!
# Even better: free 12x12 A_hat (144 params) + 12x8 B_hat (96 params) = 240 params, or real Schur / modal form (~120 params)!
# Wait: since C* is invariant under similarity transform on (A_hat, B_hat), diagonal/2x2-block parameterization removes the 144-param gauge redundancy AND guarantees stability easily!
# Let's test optimizing block-diagonal 2x2 real blocks (6 blocks of 2x2 = 24 params; each 2x2 block can represent EITHER a complex conjugate pair OR two real eigenvalues!!) + B_hat (12x8 = 96 params) = 120 params total!
print("\n=== STEP 2: ANALYTIC H2 OPTIMIZATION OF (A_hat, B_hat) AT m=12 (PURE WEIGHT + R_x OBJECTIVE) ===")
# Initialize from BT(w_S=0.2) converted to real Schur / 2x2 block diagonal form!
T_bal, T_inv, _ = balanced_transform(P11_ref, Q_V + 0.2 * Q_S_sc)
A12_init = (T_inv @ A16 @ T_bal)[:12, :12]
B12_init = (T_inv @ B16)[:12]

# Put A12_init into real block-diagonal (eigenvalue-grouped 2x2 blocks) form
ev12, vr12 = linalg.eig(A12_init)
# Group conjugate pairs and real eigenvalues into six 2x2 real blocks
used = np.zeros(12, dtype=bool)
V_real_cols = []
blocks_init = []
for i in range(12):
    if used[i]:
        continue
    if abs(ev12[i].imag) > 1e-10:
        # find conjugate
        j = np.argmin([abs(ev12[k] - ev12[i].conj()) if (k != i and not used[k]) else 1e9 for k in range(12)])
        used[i] = used[j] = True
        v = vr12[:, i]
        V_real_cols.extend([v.real, v.imag])
        a, b = ev12[i].real, ev12[i].imag
        blocks_init.append(np.array([[a, b], [-b, a]]))
    else:
        used[i] = True
        V_real_cols.append(vr12[:, i].real)
# Collect remaining real ones into pairs
# Actually let's separate pairs vs reals cleanly:
real_idx = [i for i in range(12) if abs(ev12[i].imag) <= 1e-10]
used = np.zeros(12, dtype=bool)
cols = []
for i in range(12):
    if used[i] or abs(ev12[i].imag) <= 1e-10:
        continue
    j = np.argmin([abs(ev12[k] - ev12[i].conj()) if (k != i and not used[k]) else 1e9 for k in range(12)])
    used[i] = used[j] = True
    cols.extend([vr12[:, i].real, vr12[:, i].imag])
for i in real_idx:
    cols.append(vr12[:, i].real)
M_tr = np.column_stack(cols)
A12_blk = linalg.solve(M_tr, A12_init @ M_tr)
B12_blk = linalg.solve(M_tr, B12_init)
print("  Init 12 eigenvalues:", np.round(ev12[np.argsort(-np.abs(ev12))], 4))
print("  Block-diag residual of init:", np.linalg.norm(A12_blk - linalg.block_diag(*[A12_blk[2*k:2*k+2, 2*k:2*k+2] for k in range(6)])))

# Optimize six 2x2 blocks (24 params) + B (96 params) = 120 params!
# Weighting matrices: W_v = VA^T VA + VB^T VB, W_s = w_S * (CSA_sc^T CSA_sc + CSB_sc^T CSB_sc)
# Notice: normalize CSA and CSB so A and B get balanced weight!
# In VA/VB, ref var is ~2.0 each; in CSA_sc, ref var is ~2.4; in CSB_sc, ref var is ~15.4!
# So normalizing CSA_sc and CSB_sc by their own reference traces (or using 0.25*r, 0.25*z, 1.0*n weighted by ||V_S||!) is super clean!
ref_VA = np.trace(VA16 @ P11_ref @ VA16.T)
ref_VB = np.trace(VB16 @ P11_ref @ VB16.T)
ref_SA = np.trace(CSA @ P11_ref @ CSA.T)
ref_SB = np.trace(CSB @ P11_ref @ CSB.T)
print(f"  Ref variances: VA={ref_VA:.4f}, VB={ref_VB:.4f}, SA={ref_SA:.4f}, SB={ref_SB:.4f}")

W_v = (VA16.T @ VA16) / ref_VA + (VB16.T @ VB16) / ref_VB
W_s = (CSA.T @ CSA) / ref_SA + (CSB.T @ CSB) / ref_SB

def unpack(theta):
    blks = [theta[4*k:4*k+4].reshape(2, 2) for k in range(6)]
    Ah = linalg.block_diag(*blks)
    Bh = theta[24:].reshape(12, 8)
    return Ah, Bh

def pack(Ah, Bh):
    blks = np.concatenate([Ah[2*k:2*k+2, 2*k:2*k+2].ravel() for k in range(6)])
    return np.concatenate([blks, Bh.ravel()])

# Fast Lyapunov + objective evaluation (also regularize stability max|eig| < 0.995)
def make_obj(alpha_s=0.5, use_ft=True):
    def obj(theta):
        Ah, Bh = unpack(theta)
        # check spectral radius fast on 6 2x2 blocks
        for k in range(6):
            M2 = Ah[2*k:2*k+2, 2*k:2*k+2]
            tr = M2[0,0] + M2[1,1]
            det = M2[0,0]*M2[1,1] - M2[0,1]*M2[1,0]
            disc = tr*tr - 4*det
            if disc >= 0:
                r = 0.5 * (abs(tr) + np.sqrt(disc))
            else:
                r = np.sqrt(max(det, 0.0))
            if r >= 0.992:
                return 1e6 + 1e4 * (r - 0.992)**2
        try:
            P11, P12, P22, Cx1, Cx2 = joint_covs(Ah, Bh)
            M_v = linalg.solve(P22 + 1e-14*np.eye(12), P12.T, assume_a='pos').T
            E_v = P11 - M_v @ P12.T
            if use_ft:
                G = np.block([[P22 + 1e-14*np.eye(12), Cx2], [Cx2.T, Rx[0]]])
                Rhs = np.hstack([P12, Cx1])
                M_s = linalg.solve(G, Rhs.T, assume_a='pos').T
                E_s = P11 - M_s @ Rhs.T
            else:
                E_s = E_v
            loss = np.trace(W_v @ E_v) + alpha_s * np.trace(W_s @ E_s)
            if not np.isfinite(loss):
                return 1e6
            return float(loss)
        except Exception:
            return 1e6
    return obj

theta0 = pack(A12_blk, B12_blk)
for use_ft in [False, True]:
    obj = make_obj(alpha_s=0.25, use_ft=use_ft)
    res = optimize.minimize(obj, theta0, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-10})
    Ah_opt, Bh_opt = unpack(res.x)
    r = eval_opt_readouts(Ah_opt, Bh_opt, use_feedthrough=use_ft)
    ev_opt = np.linalg.eigvals(Ah_opt)
    print(f"  H2-opt (use_ft={str(use_ft):5s}, iters={res.nit:2d}, loss={res.fun:.6f}, max|lam|={np.abs(ev_opt).max():.4f}):")
    print(f"    VA={r['VA'][0]:.4f}({r['VA'][1]:.3%}) VB={r['VB'][0]:.4f}({r['VB'][1]:.3%}) | SA={r['SA'][0]:.4f}({r['SA'][1]:.2%}) SB={r['SB'][0]:.4f}({r['SB'][1]:.2%})")
    print(f"    Opt eigs:", np.round(ev_opt[np.argsort(-np.abs(ev_opt))], 4))
