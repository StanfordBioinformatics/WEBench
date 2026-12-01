# WHY: Debug the analytical H2 gradient to machine precision, optimize the 14-unit shared LTI block purely from weights and analytical input-law statistics, assemble /work/cand_h2_v1.npz, and sample /work/val16.npy from the public input law.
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
Sig11 = solve_discrete_lyapunov(A15, M11)
Sig11 = 0.5 * (Sig11 + Sig11.T)
h_inf_15 = np.linalg.solve(np.eye(15) - A15, d15)
hd15_trans = np.zeros((256, 15))
v = -h_inf_15.copy()
for t in range(256):
    v = A15 @ v
    hd15_trans[t] = v

C_all_blocks = [CV_A, CV_B, Cr_A, Cz_A, Cn_A, Cr_B, Cz_B, Cn_B]
C_names = ['CV_A', 'CV_B', 'Cr_A', 'Cz_A', 'Cn_A', 'Cr_B', 'Cz_B', 'Cn_B']

def get_cov_bal_init(weights_8, r=14):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    P = Sig11 + (hd15_trans.T @ hd15_trans) / 256.0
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
    return Ab[:r, :r], Bb[:r], db[:r], s

# Debug grad check separately for Ar, Br, dr!
n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w_rel = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i, Br_i, dr_i, _ = get_cov_bal_init(w_rel, 14)

def make_obj_and_grad(weights_8):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw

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

        # NOTE CHECK: d(S12 - A15 S12 Ar^T) = dM12 => <L12, A15 S12 dAr^T>
        # tr(L12^T A15 S12 dAr^T) = <L12^T A15 S12, dAr>  WAIT!
        # Let X = L12^T A15 S12 (14x14). tr(X dAr^T) = sum_{i,j} X_{ij} dAr_{ij} = <X, dAr>.
        # Wait: CHECK (L12.T @ A15 @ S12_x) vs (S12_x.T @ A15.T @ L12)!
        # <L12, A15 S12 dAr^T> = tr(L12^T (A15 S12) dAr^T) = sum_{i,k} (L12^T A15 S12)_{ik} (dAr^T)_{ki}
        #   = sum_{i,k} (L12^T A15 S12)_{ik} dAr_{ik} -> THAT'S CORRECT!
        gAr = L12.T @ A15 @ S12_x + 2.0 * L22 @ Ar @ S22_x

        gBr = L12.T @ B15_Rx[0] + 2.0 * L22 @ Br @ Rx[0]
        P_adj = [np.zeros((n2, n2)) for _ in range(48)]
        for tau in range(1, 48):
            gBr += L12.T @ A15_B_Rx[tau]
            # <L12, B15_Rx dBr^T P^T> = tr(L12^T B15_Rx dBr^T P^T) = tr(P^T L12^T B15_Rx dBr^T) = <P^T L12^T B15_Rx, dBr>
            # WAIT A SECOND! LOOK AT P_adj for M12:
            # <L12, B15_Rx Br^T dP^T> = tr(L12^T B15_Rx Br^T dP^T) = <L12^T B15_Rx Br^T, dP>
            # Wait: check shape! L12 is (15,14), L12^T is (14,15), B15_Rx is (15,8), Br^T is (8,14), dP^T is (14,14).
            # In M12 = (B15_Rx Br^T) P^T: row of M12 is 15, col is 14.
            # tr(L12^T (B15_Rx Br^T) dP^T) = sum_{a,b} (L12^T B15_Rx Br^T)_{ab} dP_{ab} -> wait:
            # (L12^T B15_Rx Br^T)_{ab} * (dP^T)_{ba} = (L12^T B15_Rx Br^T)_{ab} * dP_{ab}!
            # WAIT: CHECK M12 again! Is M12 = (B15_Rx Br^T) P^T or P^T (B15_Rx Br^T)?
            # (B15_Rx Br^T) is (15,14), P^T is (14,14), so (B15_Rx Br^T) P^T is (15,14).
            # Wait: let Y = B15_Rx Br^T (15,14). <L12, Y dP^T> = tr(L12^T Y dP^T) = <L12^T Y, dP>!
            # NOW CHECK gBr for that SAME term:
            # <L12, B15_Rx dBr^T P^T> = tr(P^T L12^T B15_Rx dBr^T)!
            # WAIT!! Look at the order: tr(P^T L12^T B15_Rx dBr^T) = sum_{a,b} (P^T L12^T B15_Rx)_{ab} (dBr^T)_{ba} = <P^T L12^T B15_Rx, dBr>!
            # Wait: what about M22:
            # 2 <L22, dP Br Rx Br^T> = 2 tr(L22 dP Br Rx Br^T) = 2 tr(Br Rx Br^T L22 dP) = 2 <(Br Rx Br^T L22)^T, dP> = 2 <L22 Br Rx Br^T, dP>!
            # WAIT A SECOND! CHECK P_adj BACKPROP!
            # P_tau = P_{tau-1} @ Ar => dP_tau = dP_{tau-1} @ Ar + P_{tau-1} @ dAr.
            # <acc, dP_tau> = <acc, dP_{tau-1} Ar> + <acc, P_{tau-1} dAr>
            #   = tr(acc^T dP_{tau-1} Ar) + tr(acc^T P_{tau-1} dAr)
            #   = tr(Ar acc^T dP_{tau-1}) + tr(acc^T P_{tau-1} dAr)
            #   = <acc Ar^T, dP_{tau-1}> + <P_{tau-1}^T acc, dAr>!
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

        g_hdr = (hd15_trans @ G12 + 2.0 * hdr @ G22) / 256.0
        gv = np.zeros(n2)
        for t in range(255, -1, -1):
            gv = gv + g_hdr[t]
            v_prev = hdr[t - 1] if t > 0 else -h_inf_r
            gAr += np.outer(gv, v_prev)
            gv = Ar.T @ gv
        g_h_inf = -gv
        gdr = np.linalg.solve(I_minus_Ar.T, g_h_inf)
        gAr += np.outer(gdr, h_inf_r)

        return J, np.concatenate([gAr.ravel(), gBr.ravel(), gdr.ravel()])

    return obj_and_grad

fg = make_obj_and_grad(w_rel)
x0 = np.concatenate([Ar_i.ravel(), Br_i.ravel(), dr_i.ravel()])
f0, g0 = fg(x0)

# Check Ar, Br, dr blocks separately!
rng = np.random.default_rng(42)
for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
    d = np.zeros_like(x0)
    d[sl] = rng.standard_normal(len(x0[sl]))
    d /= np.linalg.norm(d)
    eps = 1e-7 * max(np.linalg.norm(x0[sl]), 1e-3)
    fp, _ = fg(x0 + eps * d)
    fm, _ = fg(x0 - eps * d)
    fd = (fp - fm) / (2 * eps)
    an = float(np.dot(g0, d))
    print(f"Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")
