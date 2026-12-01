# WHY: Measure exact L_A vs L_B linearity from Passes 1-2, fix scaling and t=0..255 d-transient handling in the pure-weight H2 optimizer, optimize 15->14 LTI reduction to convergence, and build /work/cand_h2_v2.npz.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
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
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_ir_N': b_ir[N], 'b_iz_N': b_iz[N], 'b_in_N': b_in[N],
        'b_hr_N': b_hr[N], 'b_hz_N': b_hz[N], 'b_hn_N': b_hn[N],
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

# 1. Check exact linearity of source L_A and L_B from Passes 1 & 2 (pure analysis of saved EXECUTE states!)
p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
hLA = p1['A__state'][:, :, sA['L']]  # (16, 256, 48)
hLB = p2['B__state'][:, :, sB['L']]  # (16, 256, 50)

# Leakage outside the 15-dim controllable subspace (due solely to tanh nonlinearity!)
hLA_15 = hLA @ UA                    # (16, 256, 15)
hLA_perp = hLA - hLA_15 @ UA.T
hLB_15 = hLB @ UB                    # (16, 256, 15)
hLB_perp = hLB - hLB_15 @ UB.T
# Compare T_AtoB @ hLA_15 vs hLB_15!
hLA_in_B = hLA_15 @ T_AtoB.T
print("=== Source L_A / L_B exactness check (from Passes 1 & 2) ===")
print(f"  L_A perp rel norm:  {np.linalg.norm(hLA_perp) / np.linalg.norm(hLA):.6e}")
print(f"  L_B perp rel norm:  {np.linalg.norm(hLB_perp) / np.linalg.norm(hLB):.6e}")
print(f"  ||T hLA_15 - hLB_15|| / ||hLB_15||: {np.linalg.norm(hLA_in_B - hLB_15) / np.linalg.norm(hLB_15):.6e}")
# Impact of perp component on V_A, V_B!
print(f"  ||V_A hLA_perp||_rms: {np.sqrt(np.mean(np.sum((hLA_perp @ sA['C_V'].T)**2, axis=-1))):.6e}")
print(f"  ||V_B hLB_perp||_rms: {np.sqrt(np.mean(np.sum((hLB_perp @ sB['C_V'].T)**2, axis=-1))):.6e}")

# 2. Pure-weight H2 optimization with FIXED scaling and EXACT t=0..255 d-response (NO arbitrary Delta_dc shock at t=0!)
# Notice: if we set Delta_dc = 0 (keep source biases c, b_hr, b_hz, b_hn UNCHANGED!),
# then at t=0 (step 1 of N), h_L(0) = 0 and h_hat_L(0) = 0 so error at t=1 is ZERO!
# And the full deterministic d-trajectory for t=1..256 is h_d(t) = sum_{k=0}^{t-1} A^k d (starting at h_d(0)=0)!
# Its mean squared error (for both t=1..256 and t=193..256!) is simply:
#   (1/256) sum_{t=1}^{256} ||C h_d(t) - C_hat h_hat_d(t)||^2  (with NO bias shift!)
# WAIT: we can also compare Delta_dc = 0 vs optimal Delta_dc (included in t=0..255)!
# Let's include exact full h_d(t) (t=1..256) in S11, S12, S22 with Delta_dc = 0!
# Wait: since h_d(t) approaches h_inf = (I-A)^{-1} d, putting full h_d(t) in S11, S12, S22 AUTOMATICALLY matches
# BOTH the steady state h_inf (for F_j!) AND the early transient t=1..20 (for E_j!) with ZERO shock at t=1!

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

def compute_M_block(A1, B1, A2, B2):
    M = B1 @ Rx[0] @ B2.T
    A1_pow, A2_pow = np.eye(A1.shape[0]), np.eye(A2.shape[0])
    for tau in range(1, 48):
        A1_pow = A1_pow @ A1
        A2_pow = A2_pow @ A2
        BR = B1 @ Rx[tau] @ B2.T
        M += A1_pow @ BR + BR @ A2_pow.T
    return M

M11 = compute_M_block(A15, B15, A15, B15)
Sig11_x = solve_discrete_lyapunov(A15, M11)
Sig11_x = 0.5 * (Sig11_x + Sig11_x.T)

# Full deterministic trajectory h_d15(t) for t=1..256 (h_d(0)=0, h_d(t) = A h_d(t-1) + d)
hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

# Pure-weight sensitivity weighting for each row of CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B!
# Derive sensitivity purely from weights of N_A and N_B:
# For unit i in N:
#   - u_n enters tanh(u_n) * (1 - z_i), typical slope ~ 0.65 * (1 - z0_i)
#   - u_z enters sig(u_z) * (h_{t-1} - n_t), typical slope ~ 0.20
#   - u_r enters sig(u_r) * (W_hn h + b_hn), typical slope ~ 0.20 * ||W_hn_row||
#   - And h_N(i) affects output directly via ||V_N[:, i]|| AND recurrently via W_h*_NN[:, i] -> V_N!
# Let's compute a clean pure-weight per-unit importance weight s_i for each unit in N_A and N_B:
#   imp_i = sqrt(||V_N[:, i]||^2 + 0.25 * ||V_N @ W_hn_NN[:, i]||^2 + 0.1 * (||V_N @ W_hz_NN[:, i]||^2 + ||V_N @ W_hr_NN[:, i]||^2))
# Let's print these pure-weight importances!
def unit_importances(s):
    VN = s['V_N']
    # Direct + 1-step + 2-step linearized propagation norm
    # Effective linear operator on N around typical gates (z ~ sig(b_z), r ~ sig(b_r))
    z0 = 1.0 / (1.0 + np.exp(-s['b_z_N']))
    r0 = 1.0 / (1.0 + np.exp(-s['b_r_N']))
    # Sensitivity of h_i to u_n: (1 - z0_i), to u_z: 0.25, to u_r: 0.25 * (1 - z0_i)
    # Outgoing impact of h_i on y: direct ||V_N[:,i]|| + recurrent ||V_N @ (I - diag(z0))^{-1} ...||
    # Use simple Neumann proxy with damping 0.5 on W_h*_NN:
    G = np.diag(z0) + 0.5 * np.diag((1 - z0) * r0) @ s['W_hn_NN']
    # Check spectral radius of G; if < 0.95 use (I-G)^{-1}, else 2-step
    rho = np.max(np.abs(np.linalg.eigvals(G)))
    if rho < 0.92:
        M_prop = VN @ np.linalg.inv(np.eye(len(z0)) - G)
    else:
        M_prop = VN @ (np.eye(len(z0)) + G + G @ G)
    out_imp = np.linalg.norm(M_prop, axis=0)
    # Also include 1-step through W_hz and W_hr (0.25 factor):
    out_imp = np.sqrt(out_imp**2 + (0.25 * np.linalg.norm(VN @ s['W_hz_NN'], axis=0))**2
                                 + (0.25 * np.linalg.norm(VN @ s['W_hr_NN'], axis=0))**2)
    w_n = out_imp * (1.0 - z0) * 0.7
    w_z = out_imp * 0.35
    w_r = out_imp * (1.0 - z0) * 0.25
    return w_r, w_z, w_n, rho

wr_A, wz_A, wn_A, rhoA = unit_importances(sA)
wr_B, wz_B, wn_B, rhoB = unit_importances(sB)
print(f"\nPure-weight N sensitivities: rhoA={rhoA:.3f}, rhoB={rhoB:.3f}")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f}")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f}")

# Build weighted C matrix Cw directly in output-y units (CV has weight 1.0, C_r/z/n rows weighted by wr/wz/wn)!
# Wait: scale gate weights by a mild safety factor alpha_g (e.g. 1.0) so both y_L and y_N are balanced!
# Actually, let's check both alpha_g = 1.0 and alpha_g = 1.5!
C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def build_W_mat(alpha_g=1.2):
    Cw = np.vstack([
        1.0 * CV_A,
        1.0 * CV_B,
        alpha_g * wr_A[:, None] * Cr_A,
        alpha_g * wz_A[:, None] * Cz_A,
        alpha_g * wn_A[:, None] * Cn_A,
        alpha_g * wr_B[:, None] * Cr_B,
        alpha_g * wz_B[:, None] * Cz_B,
        alpha_g * wn_B[:, None] * Cn_B,
    ])
    return Cw, Cw.T @ Cw

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def run_h2_opt(alpha_g=1.2, maxiter=1500, label=""):
    Cw, W_mat = build_W_mat(alpha_g)
    # Cov-balanced init using S11_full and Q from Cw!
    Q = solve_discrete_lyapunov(A15.T, W_mat)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(S11_full)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    sinv = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ sinv
    T = sinv @ U.T @ Rq.T
    Ar_i = (T @ A15 @ T_inv)[:n2, :n2]
    Br_i = (T @ B15)[:n2]
    dr_i = (T @ d15)[:n2]

    # Whiten (Ar_i, Br_i, dr_i) so S22_init = I (all entries Ar, Br, dr are O(1)!)
    M22_i = compute_M_block(Ar_i, Br_i, Ar_i, Br_i)
    S22_i = solve_discrete_lyapunov(Ar_i, M22_i)
    hdr_i = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar_i @ v + dr_i
        hdr_i[t] = v
    S22_i = 0.5 * (S22_i + S22_i.T) + (hdr_i.T @ hdr_i) / 256.0
    ev2, U2 = np.linalg.eigh(S22_i)
    Ww = np.diag(1.0 / np.sqrt(ev2)) @ U2.T
    Winv = U2 @ np.diag(np.sqrt(ev2))
    Ar_i = Ww @ Ar_i @ Winv
    Br_i = Ww @ Br_i
    dr_i = Ww @ dr_i
    print(f"\n[{label}] Whitened init norms: ||Ar||={np.linalg.norm(Ar_i):.3f}, ||Br||={np.linalg.norm(Br_i):.3f}, ||dr||={np.linalg.norm(dr_i):.3f}")

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8)
        dr = x[n2*n2 + n2*8:]

        if np.max(np.abs(np.linalg.eigvals(Ar))) >= 0.998:
            return 1e12, np.zeros_like(x)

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

        # Full deterministic d trajectory h_d(t) for t=1..256 (h_d(0)=0, NO Delta_dc shift!)
        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        K = np.linalg.solve(S22, S12.T).T
        Err = S11 - K @ S12.T
        J = float(np.trace(W_mat @ Err))

        G12 = -2.0 * W_mat @ K
        G22 = K.T @ W_mat @ K

        GJ = np.block([[np.zeros((n1, n1)), 0.5 * G12], [0.5 * G12.T, G22]])
        LJ = solve_discrete_lyapunov(AJ.T, GJ)
        LJ = 0.5 * (LJ + LJ.T)
        L12 = 2.0 * LJ[:n1, n1:]
        L22 = LJ[n1:, n1:]

        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x
        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            gBr += Ar_pows[tau].T @ L12.T @ B15_Rx[tau]
            P_adj[tau] += L12.T @ B15_Rx[tau] @ Br.T
            Br_Rx = Br @ Rx[tau]
            P_adj[tau] += 2.0 * L22 @ (Br_Rx @ Br.T)
            gBr += 2.0 * (Ar_pows[tau].T @ L22 @ Br_Rx + L22 @ Ar_pows[tau] @ Br_Rx)

        acc = np.zeros((n2, n2))
        for tau in range(47, 0, -1):
            acc = acc + P_adj[tau]
            gAr += Ar_pows[tau - 1].T @ acc
            acc = acc @ Ar.T

        # Backprop full hdr (v_t = Ar v_{t-1} + dr, v_0 = 0):
        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([Ar_i.ravel(), Br_i.ravel(), dr_i.ravel()])
    f0, g0 = obj_and_grad(x0)
    rng = np.random.default_rng(123)
    for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
        d = np.zeros_like(x0)
        d[sl] = rng.standard_normal(len(x0[sl])); d /= np.linalg.norm(d)
        eps = 1e-6
        fp, _ = obj_and_grad(x0 + eps * d)
        fm, _ = obj_and_grad(x0 - eps * d)
        fd = (fp - fm) / (2 * eps)
        an = float(np.dot(g0, d))
        print(f"  Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")

    res = minimize(obj_and_grad, x0, jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-11})
    print(f"  L-BFGS-B: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f})")

    Ar = res.x[:n2*n2].reshape(n2, n2)
    Br = res.x[n2*n2:n2*n2+n2*8].reshape(n2, 8)
    dr = res.x[n2*n2+n2*8:]

    # Evaluate final errors (both all steps and Q4 steady-state!)
    AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar]])
    BJ = np.vstack([B15, Br])
    SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
    SJ = 0.5 * (SJ + SJ.T)
    S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]
    hdr = np.zeros((256, n2))
    v = np.zeros(n2)
    for t in range(256):
        v = Ar @ v + dr
        hdr[t] = v
    S11 = S11_x + S11_d
    S12 = S12_x + (hd15.T @ hdr) / 256.0
    S22 = S22_x + (hdr.T @ hdr) / 256.0
    K = np.linalg.solve(S22, S12.T).T
    Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

    # Also check steady-state DC mismatch with Delta_dc = 0!
    h_inf_15 = np.linalg.solve(np.eye(n1) - A15, d15)
    h_inf_r = np.linalg.solve(np.eye(n2) - Ar, dr)
    dc_diff_vec = h_inf_15 - K @ h_inf_r

    print(f"  [{label}] max|eig(Ar)|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        dc_err = np.linalg.norm(C @ dc_diff_vec)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f}), dc_err={dc_err:.5f}")
    return Ar, Br, dr, K, S22

Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = run_h2_opt(alpha_g=1.5, maxiter=1500, label="H2-opt v2 (zero-Delta_dc, alpha_g=1.5)")

# Assemble /work/cand_h2_v2.npz (whitened to eps_L = 1e-4, Delta_dc = 0!)
eps_L = 1e-4
ev_f, U_f = np.linalg.eigh(S22_opt)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))

Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt

C_hat_w = {name: C @ K_opt @ T_w_inv for name, C in zip(C_names, C_all_blocks)}

H = 44
nL, nNA, nNB = 14, 16, 14
slL, slA, slB = slice(0, nL), slice(nL, nL + nNA), slice(nL + nNA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

zL = 0.5 * np.ones(nL)
rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)

W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N']; b_hz[slA] = sA['b_hz_N']; b_hn[slA] = sA['b_hn_N']

W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N']; b_hz[slB] = sB['b_hz_N']; b_hn[slB] = sB['b_hn_N']

V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64)
c = c.astype(np.float64)

np.savez('/work/cand_h2_v2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("\nSaved /work/cand_h2_v2.npz; max abs weights:",
      {k: f"{np.abs(a).max():.3e}" for k, a in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]})
