# WHY: Eliminate the 196-dim similarity gauge redundancy by optimizing Ar in real block-diagonal modal form with full BFGS and analytically calibrated gate-slope weights, purely from weights and analytical input-law statistics.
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
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N],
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

T_AtoB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20) @ np.linalg.pinv(krylov(A15, np.hstack([B15, dB15[:, None]]), 20))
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
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)

hd15 = np.zeros((256, 15))
v = np.zeros(15)
for t in range(256):
    v = A15 @ v + d15
    hd15[t] = v
S11_d = (hd15.T @ hd15) / 256.0
S11_full = Sig11_x + S11_d

# Pure-weight analytical Gaussian-quadrature gate-slope sensitivity weights!
# For unit i in N, pre-activation variance from x and L (plus rough 0.25*||W_h*_NN||^2 from h_N):
gh_x, gh_w = np.polynomial.hermite.hermgauss(21)
gh_z = gh_x * np.sqrt(2.0)
gh_p = gh_w / np.sqrt(np.pi)

def gauss_E_sig(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))
    return np.sum(s * gh_p[None, :], axis=1), np.sum((s * (1.0 - s)) * gh_p[None, :], axis=1)

def gauss_E_tanhp(mu, sd):
    u = mu[:, None] + sd[:, None] * gh_z[None, :]
    th = np.tanh(u)
    return np.sum((1.0 - th**2) * gh_p[None, :], axis=1)

def analytic_N_weights(s, Cr, Cz, Cn):
    # Pre-activation mean & std from (x, L, and typical h_N std ~ 0.4)
    mu_r = s['b_r_N'] + Cr @ h_inf_15
    mu_z = s['b_z_N'] + Cz @ h_inf_15
    var_r = np.diag(Cr @ Sig11_x @ Cr.T) + np.diag(s['W_ir_N'] @ Rx[0] @ s['W_ir_N'].T) + 0.16 * np.sum(s['W_hr_NN']**2, axis=1)
    var_z = np.diag(Cz @ Sig11_x @ Cz.T) + np.diag(s['W_iz_N'] @ Rx[0] @ s['W_iz_N'].T) + 0.16 * np.sum(s['W_hz_NN']**2, axis=1)
    Er, Erp = gauss_E_sig(mu_r, np.sqrt(var_r))
    Ez, Ezp = gauss_E_sig(mu_z, np.sqrt(var_z))
    mu_n = s['b_in_N'] + Er * (s['b_hn_N'] + Cn @ h_inf_15)
    var_n = (Er**2) * (np.diag(Cn @ Sig11_x @ Cn.T) + 0.16 * np.sum(s['W_hn_NN']**2, axis=1)) + np.diag(s['W_in_N'] @ Rx[0] @ s['W_in_N'].T)
    Enp = gauss_E_tanhp(mu_n, np.sqrt(var_n))

    # Linearized steady-state output propagation from h_N perturbation dh_N:
    # h_t = z h_{t-1} + (1 - z) tanh(...) -> dh_t ~ diag(Ez) dh_{t-1} + diag((1-Ez)*Enp*Er) W_hn_NN dh_{t-1} + ...
    J_NN = np.diag(Ez) + np.diag((1.0 - Ez) * Enp * Er) @ s['W_hn_NN']
    rho = np.max(np.abs(np.linalg.eigvals(J_NN)))
    # Solve observability-like norm of V_N through J_NN: Q_N - J_NN^T Q_N J_NN = V_N^T V_N
    # Wait: for a white/colored disturbance in h_N, output MSE gain from unit i is sqrt((Q_N)_{ii})!
    # Check if rho < 0.98!
    VN = s['V_N']
    if rho < 0.98:
        QN = solve_discrete_lyapunov(J_NN.T, VN.T @ VN)
        # Note: for correlated low-freq errors, steady-state gain ||V_N (I - J_NN)^{-1}|| is upper bound;
        # white-noise gain sqrt(diag(QN)) is lower bound! Take geometric mean or RMS!
        gain_white = np.sqrt(np.maximum(np.diag(QN), 0))
        gain_dc = np.linalg.norm(VN @ np.linalg.inv(np.eye(len(Ez)) - J_NN), axis=0)
        gain_h = np.sqrt(gain_white * gain_dc)
    else:
        gain_h = np.linalg.norm(VN, axis=0) / np.maximum(1.0 - Ez, 0.2)

    # Sensitivity of h_i to perturbations in u_n (via Cn), u_z (via Cz), u_r (via Cr):
    # Note: du_n = Er * d(Cn h_L), so dh_i/d(Cn h_L) = (1 - Ez) * Enp * Er
    # dh_i/d(Cz h_L) = Ezp * std(h - n) ~ Ezp * 0.6
    # dh_i/d(Cr h_L) = (1 - Ez) * Enp * Erp * std(W_hn h + b_hn)
    std_hn = np.sqrt(np.diag(Cn @ Sig11_x @ Cn.T) + (Cn @ h_inf_15 + s['b_hn_N'])**2 + 0.16 * np.sum(s['W_hn_NN']**2, axis=1))
    w_n = gain_h * (1.0 - Ez) * Enp * Er
    w_z = gain_h * Ezp * 0.6
    w_r = gain_h * (1.0 - Ez) * Enp * Erp * std_hn
    return w_r, w_z, w_n, rho

wr_A, wz_A, wn_A, rhoA = analytic_N_weights(sA, Cr_A, Cz_A, Cn_A)
wr_B, wz_B, wn_B, rhoB = analytic_N_weights(sB, Cr_B, Cz_B, Cn_B)
print(f"Analytic Gaussian-slope N sensitivities: rhoA={rhoA:.4f}, rhoB={rhoB:.4f}")
print(f"  A: mean w_r={wr_A.mean():.3f}, w_z={wz_A.mean():.3f}, w_n={wn_A.mean():.3f} (max={max(wr_A.max(),wz_A.max(),wn_A.max()):.3f})")
print(f"  B: mean w_r={wr_B.mean():.3f}, w_z={wz_B.mean():.3f}, w_n={wn_B.mean():.3f} (max={max(wr_B.max(),wz_B.max(),wn_B.max()):.3f})")

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

Cw = np.vstack([
    CV_A,
    CV_B,
    wr_A[:, None] * Cr_A,
    wz_A[:, None] * Cz_A,
    wn_A[:, None] * Cn_A,
    wr_B[:, None] * Cr_B,
    wz_B[:, None] * Cz_B,
    wn_B[:, None] * Cn_B,
])
W_mat = Cw.T @ Cw

# Convert Cov-BT 14x14 matrix into exact real block-diagonal modal form!
Q_bal = solve_discrete_lyapunov(A15.T, W_mat)
Q_bal = 0.5 * (Q_bal + Q_bal.T)
ep, Up = np.linalg.eigh(S11_full)
eq, Uq = np.linalg.eigh(Q_bal)
Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
U_b, s_b, Vt_b = svd(Rq.T @ Rp)
sinv = np.diag(1.0 / np.sqrt(s_b))
T_inv = Rp @ Vt_b.T @ sinv
T_bal = sinv @ U_b.T @ Rq.T
Ar_bt = (T_bal @ A15 @ T_inv)[:14, :14]
Br_bt = (T_bal @ B15)[:14]
dr_bt = (T_bal @ d15)[:14]

def to_modal_init(A_in, B_in, d_in):
    vals, vecs = np.linalg.eig(A_in)
    # Group real and complex conjugate pairs
    used = np.zeros(len(vals), dtype=bool)
    real_poles = []
    cplx_poles = []
    cols = []
    for i in range(len(vals)):
        if used[i]: continue
        if abs(vals[i].imag) < 1e-10:
            used[i] = True
            real_poles.append(float(vals[i].real))
            v = np.real(vecs[:, i])
            cols.append(v / np.linalg.norm(v))
        else:
            # Find conjugate
            j = i + 1 + np.argmin(np.abs(vals[i+1:] - np.conj(vals[i])))
            used[i] = used[j] = True
            a, b = float(vals[i].real), abs(float(vals[i].imag))
            cplx_poles.append((a, b))
            vi = vecs[:, i] if vals[i].imag >= 0 else vecs[:, j]
            vr, vm = np.real(vi), np.imag(vi)
            # A (vr + i vm) = (a + i b)(vr + i vm) => A vr = a vr - b vm, A vm = b vr + a vm
            # Wait: A [vr, vm] = [vr, vm] [[a, b], [-b, a]]!
            scale = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vm)**2)
            cols.append(vr / scale)
            cols.append(vm / scale)
    P_mod = np.column_stack(cols)
    A_mod = np.linalg.solve(P_mod, A_in @ P_mod)
    B_mod = np.linalg.solve(P_mod, B_in)
    d_mod = np.linalg.solve(P_mod, d_in)
    return real_poles, cplx_poles, A_mod, B_mod, d_mod

rp0, cp0, A_m0, B_m0, d_m0 = to_modal_init(Ar_bt, Br_bt, dr_bt)
print(f"\nCov-BT init modal structure: {len(rp0)} real + {len(cp0)} complex pairs")
print("  real poles:", np.round(rp0, 5))
print("  cplx poles:", [(round(a,5), round(b,5)) for a,b in cp0])

# Precompute A15_B_Rx and B15_Rx
n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

def optimize_modal(real_poles_init, cplx_poles_init, Br_init, dr_init, label="", maxiter=600):
    nr = len(real_poles_init)
    nc = len(cplx_poles_init)
    assert nr + 2 * nc == n2

    # Normalize each real row and each 2x2 complex pair of (Br_init, dr_init) to unit RMS state variance!
    def build_Ar(p_vec):
        Ar = np.zeros((n2, n2))
        for i in range(nr):
            Ar[i, i] = p_vec[i]
        idx = nr
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            Ar[idx, idx] = a;     Ar[idx, idx+1] = b
            Ar[idx+1, idx] = -b;  Ar[idx+1, idx+1] = a
            idx += 2
        return Ar

    p0 = np.array(real_poles_init + [x for pair in cplx_poles_init for x in pair], dtype=np.float64)
    Ar0 = build_Ar(p0)
    # Rescale each modal block independently so its stationary variance is ~1 (preserves modal structure of Ar!)
    M22_0 = compute_M_block(Ar0, Br_init, Ar0, Br_init)
    S22_0 = solve_discrete_lyapunov(Ar0, M22_0)
    Br0 = Br_init.copy(); dr0 = dr_init.copy()
    for i in range(nr):
        sc = np.sqrt(max(S22_0[i, i], 1e-12))
        Br0[i] /= sc; dr0[i] /= sc
    idx = nr
    for k in range(nc):
        sc = np.sqrt(max(0.5*(S22_0[idx, idx] + S22_0[idx+1, idx+1]), 1e-12))
        Br0[idx:idx+2] /= sc; dr0[idx:idx+2] /= sc
        idx += 2

    def obj_and_grad(x):
        p_vec = x[:n2]
        Br = x[n2:n2 + n2*8].reshape(n2, 8)
        dr = x[n2 + n2*8:]

        # Check stability fast directly from modal poles!
        for i in range(nr):
            if abs(p_vec[i]) >= 0.998:
                return 1e12, np.zeros_like(x)
        for k in range(nc):
            a, b = p_vec[nr + 2*k], p_vec[nr + 2*k + 1]
            if a*a + b*b >= 0.998**2:
                return 1e12, np.zeros_like(x)

        Ar = build_Ar(p_vec)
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

        hdr = np.zeros((256, n2))
        v = np.zeros(n2)
        for t in range(256):
            v = Ar @ v + dr
            hdr[t] = v

        S11 = S11_x + S11_d
        S12 = S12_x + (hd15.T @ hdr) / 256.0
        S22 = S22_x + (hdr.T @ hdr) / 256.0

        # Tiny ridge guard only if near-singular during line search
        if np.linalg.cond(S22) > 1e12:
            return 1e12, np.zeros_like(x)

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

        g_hdr = (hd15 @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        gdr = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            gdr += gv
            if t > 0:
                gAr += np.outer(gv, hdr[t - 1])
            gv = Ar.T @ gv

        # Project gAr onto modal parameters p_vec!
        gp = np.zeros(n2)
        for i in range(nr):
            gp[i] = gAr[i, i]
        idx = nr
        for k in range(nc):
            gp[nr + 2*k]     = gAr[idx, idx] + gAr[idx+1, idx+1]
            gp[nr + 2*k + 1] = gAr[idx, idx+1] - gAr[idx+1, idx]
            idx += 2

        return J, np.concatenate([gp, gBr.ravel(), gdr.ravel()])

    x0 = np.concatenate([p0, Br0.ravel(), dr0.ravel()])
    f0, g0 = obj_and_grad(x0)
    res = minimize(obj_and_grad, x0, jac=True, method='BFGS', options={'maxiter': maxiter, 'gtol': 1e-10})
    pf = res.x[:n2]
    Ar = build_Ar(pf)
    Br = res.x[n2:n2+n2*8].reshape(n2, 8)
    dr = res.x[n2+n2*8:]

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

    print(f"\n=== [{label}] BFGS: nit={res.nit}, success={res.success}, J={f0:.6e} -> {res.fun:.6e} (sqrt ratio={np.sqrt(res.fun/f0):.4f}) ===")
    print(f"  ||grad||_inf = {np.max(np.abs(res.jac)):.3e}, max|eig|={np.max(np.abs(np.linalg.eigvals(Ar))):.6f}")
    print(f"  real poles: {np.round(pf[:nr], 5)}")
    print(f"  cplx poles: {[(round(pf[nr+2*k],5), round(pf[nr+2*k+1],5)) for k in range(nc)]}")
    for name, C in zip(C_names, C_all_blocks):
        num = np.trace(C @ Err @ C.T)
        den = np.trace(C @ S11 @ C.T)
        print(f"    {name:6s}: rel={np.sqrt(max(num,0)/den):.5f} (rms={np.sqrt(max(num,0)):.5f})")
    return res.fun, Ar, Br, dr, K, S22

# Run 1: Natural modal topology from Cov-BT!
best_J, best_sol = 1e99, None
J1, *sol1 = optimize_modal(rp0, cp0, B_m0, d_m0, label=f"Modal ({len(rp0)}r+{len(cp0)}c) from Cov-BT", maxiter=600)
if J1 < best_J: best_J, best_sol = J1, sol1

# Run 2: Also test modal init directly from A15's 15 modes dropping the fastest/weakest real pole (0.50026)!
rp15, cp15, _, B15_m, d15_m = to_modal_init(A15, B15, d15)
print(f"\nA15 exact modal poles: {len(rp15)} real {np.round(rp15,5)}, {len(cp15)} cplx {[(round(a,5),round(b,5)) for a,b in cp15]}")
# Drop smallest real pole (0.50026) -> 6 real + 4 complex pairs!
drop_idx = int(np.argmin(np.abs(rp15)))
keep_r = [i for i in range(len(rp15)) if i != drop_idx]
keep_rows = keep_r + list(range(len(rp15), 15))
J2, *sol2 = optimize_modal([rp15[i] for i in keep_r], cp15, B15_m[keep_rows], d15_m[keep_rows],
                           label=f"Modal (6r+4c) from A15 dropping {rp15[drop_idx]:.4f}", maxiter=600)
if J2 < best_J: best_J, best_sol = J2, sol2

# Run 3: Drop one real pole AND convert the nearly-real complex pair (0.8018 +- 0.0037j) to 2 real?
# Actually test 8r+3c by merging the pair with smallest imag part (0.80175 +- 0.00369j -> single real pole 0.80175) -> 8 real + 3 complex!
# Wait: 7 real + 1 real = 8 real, 3 complex = 14!
min_im_k = int(np.argmin([abs(b) for a, b in cp15]))
r_start = len(rp15) + 2 * min_im_k
rp_8 = rp15 + [cp15[min_im_k][0]]
cp_3 = [cp15[k] for k in range(len(cp15)) if k != min_im_k]
rows_83 = list(range(len(rp15))) + [r_start] + [len(rp15) + 2*k + o for k in range(len(cp15)) if k != min_im_k for o in (0,1)]
J3, *sol3 = optimize_modal(rp_8, cp_3, B15_m[rows_83], d15_m[rows_83],
                           label=f"Modal (8r+3c) merging pair {cp15[min_im_k]}", maxiter=600)
if J3 < best_J: best_J, best_sol = J3, sol3

# Save the best modal candidate to /work/cand_h2_modal.npz!
Ar_opt, Br_opt, dr_opt, K_opt, S22_opt = best_sol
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

zL = 0.5 * np.ones(nL); rL = 0.5 * np.ones(nL)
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
V = V.astype(np.float64); c = c.astype(np.float64)
np.savez('/work/cand_h2_modal.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print(f"\nSaved best modal candidate (J={best_J:.6e}) to /work/cand_h2_modal.npz; max|W_hh|={np.abs(W_hh).max():.3e}, max|V|={np.abs(V).max():.3e}")
