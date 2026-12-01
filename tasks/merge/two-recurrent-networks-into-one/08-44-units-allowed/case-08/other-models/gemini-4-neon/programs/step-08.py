# WHY: Optimize the 14-dim shared LTI block purely from weights and analytical input-law statistics, assemble /work/cand_h2_v1.npz in the submission schema, and generate /work/val16.npy from the public input law.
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

n1, n2 = 15, 14
A15_B_Rx = [None] * 48
A15_pow = np.eye(n1)
for tau in range(48):
    A15_B_Rx[tau] = A15_pow @ B15 @ Rx[tau]
    A15_pow = A15_pow @ A15
B15_Rx = [B15 @ Rx[tau] for tau in range(48)]

# Note: rescale (Br, dr) by 1000 during optimization so Ar, Br, dr are all O(1) for L-BFGS-B!
SCALE_B = 1000.0

def make_obj_and_grad(weights_8):
    Cw = np.vstack([w * C for w, C in zip(weights_8, C_all_blocks)])
    W_mat = Cw.T @ Cw

    def obj_and_grad(x):
        Ar = x[:n2*n2].reshape(n2, n2)
        Br = x[n2*n2:n2*n2 + n2*8].reshape(n2, 8) / SCALE_B
        dr = x[n2*n2 + n2*8:] / SCALE_B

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

        return J, np.concatenate([gAr.ravel(), (gBr / SCALE_B).ravel(), (gdr / SCALE_B).ravel()])

    return obj_and_grad

rms_blocks = [np.sqrt(np.trace(C @ Sig11 @ C.T)) for C in C_all_blocks]
w_rel = [2.0/rms_blocks[0], 2.0/rms_blocks[1]] + [1.0/rms_blocks[k] for k in range(2, 8)]
Ar_i, Br_i, dr_i, _ = get_cov_bal_init(w_rel, 14)

# Note: whiten initial Ar_i, Br_i, dr_i so S22_init = I (great conditioning for L-BFGS-B!)
M22_i = compute_M_block(Ar_i, Br_i, Ar_i, Br_i)
S22_i = solve_discrete_lyapunov(Ar_i, M22_i)
S22_i = 0.5 * (S22_i + S22_i.T)
ev2, U2 = np.linalg.eigh(S22_i)
W_whiten = np.diag(1.0 / np.sqrt(ev2)) @ U2.T   # W S22 W^T = I
W_inv = U2 @ np.diag(np.sqrt(ev2))
Ar_i = W_whiten @ Ar_i @ W_inv
Br_i = W_whiten @ Br_i
dr_i = W_whiten @ dr_i

fg = make_obj_and_grad(w_rel)
x0 = np.concatenate([Ar_i.ravel(), (Br_i * SCALE_B).ravel(), (dr_i * SCALE_B).ravel()])
f0, g0 = fg(x0)

# Grad check with eps=1e-6 on whitened O(1) coordinates!
rng = np.random.default_rng(7)
for name, sl in [('Ar', slice(0, n2*n2)), ('Br', slice(n2*n2, n2*n2+n2*8)), ('dr', slice(n2*n2+n2*8, len(x0)))]:
    d = np.zeros_like(x0)
    d[sl] = rng.standard_normal(len(x0[sl]))
    d /= np.linalg.norm(d)
    eps = 1e-6
    fp, _ = fg(x0 + eps * d)
    fm, _ = fg(x0 - eps * d)
    fd = (fp - fm) / (2 * eps)
    an = float(np.dot(g0, d))
    print(f"Whitened Grad check {name}: fd={fd:.10e}, an={an:.10e}, rel_err={abs(fd-an)/max(abs(an),1e-15):.2e}")

res = minimize(fg, x0, jac=True, method='L-BFGS-B', options={'maxiter': 800, 'ftol': 1e-15, 'gtol': 1e-12})
print(f"L-BFGS-B: nit={res.nit}, success={res.success}, msg={res.message}, J={f0:.6e} -> {res.fun:.6e}")

Ar_opt = res.x[:n2*n2].reshape(n2, n2)
Br_opt = res.x[n2*n2:n2*n2+n2*8].reshape(n2, 8) / SCALE_B
dr_opt = res.x[n2*n2+n2*8:] / SCALE_B

# Recompute exact joint covariance and optimal C* for (Ar_opt, Br_opt, dr_opt)
AJ = np.block([[A15, np.zeros((n1, n2))], [np.zeros((n2, n1)), Ar_opt]])
BJ = np.vstack([B15, Br_opt])
SJ = solve_discrete_lyapunov(AJ, compute_M_block(AJ, BJ, AJ, BJ))
SJ = 0.5 * (SJ + SJ.T)
S11_x, S12_x, S22_x = SJ[:n1, :n1], SJ[:n1, n1:], SJ[n1:, n1:]

h_inf_r = np.linalg.solve(np.eye(n2) - Ar_opt, dr_opt)
hdr = np.zeros((256, n2))
v = -h_inf_r.copy()
for t in range(256):
    v = Ar_opt @ v
    hdr[t] = v

S11 = S11_x + (hd15_trans.T @ hd15_trans) / 256.0
S12 = S12_x + (hd15_trans.T @ hdr) / 256.0
S22 = S22_x + (hdr.T @ hdr) / 256.0
K = np.linalg.solve(S22, S12.T).T
Err = 0.5 * ((S11 - K @ S12.T) + (S11 - K @ S12.T).T)

print("\n=== Converged Analytical H2 Errors ===")
for name, C in zip(C_names, C_all_blocks):
    num = np.trace(C @ Err @ C.T)
    den = np.trace(C @ S11 @ C.T)
    print(f"  {name:6s}: rel_err = {np.sqrt(max(num,0)/den):.5f}  (abs_rms = {np.sqrt(max(num,0)):.5f} / {np.sqrt(den):.4f})")

# Whiten optimized (Ar_opt, Br_opt, dr_opt) so Cov(h_L) = eps_L^2 * I_{14} with eps_L = 1e-4!
eps_L = 1e-4
S22_tot = S22_x + np.outer(h_inf_r, h_inf_r)
ev_f, U_f = np.linalg.eigh(S22_tot)
T_w = eps_L * np.diag(1.0 / np.sqrt(ev_f)) @ U_f.T
T_w_inv = (1.0 / eps_L) * U_f @ np.diag(np.sqrt(ev_f))

Ar_w = T_w @ Ar_opt @ T_w_inv
Br_w = T_w @ Br_opt
dr_w = T_w @ dr_opt
h_inf_w = T_w @ h_inf_r

# Optimal C_hat in whitened coords + exact steady-state bias offsets!
C_hat_w = {}
Delta_dc = {}
for name, C in zip(C_names, C_all_blocks):
    Ch = C @ K @ T_w_inv
    C_hat_w[name] = Ch
    Delta_dc[name] = C @ h_inf_15 - Ch @ h_inf_w

# Assemble the 44-unit merged GRU!
# Units 0..13: L (14), Units 14..29: N_A (16), Units 30..43: N_B (14)
H = 44
nL, nNA, nNB = 14, 16, 14
slL = slice(0, nL)
slA = slice(nL, nL + nNA)
slB = slice(nL + nNA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V = np.zeros((8, H)); c = np.zeros(8)

# L block: choose z_L = 0.5 (b_iz=b_hz=0), r_L = 0.5 (b_ir=b_hr=0)
# Wait: even cleaner: z_L = 0.5, r_L = 0.5 -> (1-z_L)=0.5, (1-z_L)*r_L=0.25!
# Check RMS of u_n = (h_L(t) - 0.5 h_L(t-1)) / 0.5 = 2 h_L(t) - h_L(t-1) -> RMS <= 3e-4, cubic error ~ 1e-11!
zL = 0.5 * np.ones(nL)
rL = 0.5 * np.ones(nL)
W_in[slL] = Br_w / (1.0 - zL)[:, None]
W_hn[slL, slL] = (Ar_w - np.diag(zL)) / ((1.0 - zL) * rL)[:, None]
b_in[slL] = dr_w / (1.0 - zL)
b_hn[slL] = 0.0

# N_A block
W_ir[slA] = sA['W_ir_N']; W_iz[slA] = sA['W_iz_N']; W_in[slA] = sA['W_in_N']
W_hr[slA, slA] = sA['W_hr_NN']; W_hz[slA, slA] = sA['W_hz_NN']; W_hn[slA, slA] = sA['W_hn_NN']
W_hr[slA, slL] = C_hat_w['Cr_A']; W_hz[slA, slL] = C_hat_w['Cz_A']; W_hn[slA, slL] = C_hat_w['Cn_A']
b_ir[slA] = sA['b_ir_N']; b_iz[slA] = sA['b_iz_N']; b_in[slA] = sA['b_in_N']
b_hr[slA] = sA['b_hr_N'] + Delta_dc['Cr_A']
b_hz[slA] = sA['b_hz_N'] + Delta_dc['Cz_A']
b_hn[slA] = sA['b_hn_N'] + Delta_dc['Cn_A']

# N_B block
W_ir[slB] = sB['W_ir_N']; W_iz[slB] = sB['W_iz_N']; W_in[slB] = sB['W_in_N']
W_hr[slB, slB] = sB['W_hr_NN']; W_hz[slB, slB] = sB['W_hz_NN']; W_hn[slB, slB] = sB['W_hn_NN']
W_hr[slB, slL] = C_hat_w['Cr_B']; W_hz[slB, slL] = C_hat_w['Cz_B']; W_hn[slB, slL] = C_hat_w['Cn_B']
b_ir[slB] = sB['b_ir_N']; b_iz[slB] = sB['b_iz_N']; b_in[slB] = sB['b_in_N']
b_hr[slB] = sB['b_hr_N'] + Delta_dc['Cr_B']
b_hz[slB] = sB['b_hz_N'] + Delta_dc['Cz_B']
b_hn[slB] = sB['b_hn_N'] + Delta_dc['Cn_B']

# Output V, c
V[0:4, slL] = C_hat_w['CV_A']; V[0:4, slA] = sA['V_N']; c[0:4] = sA['c'] + Delta_dc['CV_A']
V[4:8, slL] = C_hat_w['CV_B']; V[4:8, slB] = sB['V_N']; c[4:8] = sB['c'] + Delta_dc['CV_B']

W_ih = np.vstack([W_ir, W_iz, W_in]).astype(np.float64)
W_hh = np.vstack([W_hr, W_hz, W_hn]).astype(np.float64)
b_ih = np.concatenate([b_ir, b_iz, b_in]).astype(np.float64)
b_hh = np.concatenate([b_hr, b_hz, b_hn]).astype(np.float64)
V = V.astype(np.float64)
c = c.astype(np.float64)

print("\n=== Candidate /work/cand_h2_v1.npz sanity check ===")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    print(f"  {name:4s} shape={str(arr.shape):10s} max_abs={np.abs(arr).max():.4e} finite={np.all(np.isfinite(arr))}")
print("  Max |Delta_dc| per block:", {k: round(float(np.abs(v).max()), 6) for k, v in Delta_dc.items()})

np.savez('/work/cand_h2_v1.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)

# Generate 16 independent 256-step sequences from the EXACT public input law!
def sample_input_law(n, T=256, seed=20261129):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, 8), dtype=np.float64)
    vals_129 = np.arange(-64, 65) / 64.0
    a_pulse_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
    for i in range(n):
        # Channels 0, 1, 2: piecewise constant segments of length U{8..48}
        for ch in [0, 1, 2]:
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_129[int(rng.integers(0, 129))]
                X[i, t:min(T, t + seg_len), ch] = val
                t += seg_len
        # Channels 3, 4, 5: amplitude a uniform in {16/64 .. 64/64}, iid uniform in [-a, a] multiples of 1/64
        for ch in [3, 4, 5]:
            m = int(rng.integers(16, 65))
            ks = rng.integers(-m, m + 1, size=T)
            X[i, :, ch] = ks / 64.0
        # Channels 6, 7: correlated pulses
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                plen = int(rng.integers(1, 4))
                a = a_pulse_vals[int(rng.integers(0, len(a_pulse_vals)))]
                u = rng.random()
                if u < 0.5:
                    b = a
                elif u < 0.75:
                    b = -a
                else:
                    b = 0.0
                end = min(T, t + plen)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = b
                t = end
            else:
                t += 1
    return X

val16 = sample_input_law(16, 256, seed=101)
np.save('/work/val16.npy', val16)
print(f"\nSaved /work/val16.npy shape={val16.shape}, min={val16.min()}, max={val16.max()}, "
      f"emp vars={np.round(val16.var(axis=(0,1)), 4)}")
