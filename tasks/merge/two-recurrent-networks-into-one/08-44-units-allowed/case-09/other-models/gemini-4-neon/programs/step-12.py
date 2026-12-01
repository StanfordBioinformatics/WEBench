# WHY: Compute weight-based analytical per-row output sensitivities for S_A and S_B gates, and optimize the 14-D LTI core via gauge-free block-companion modal parameterization and cancellation-free analytical H2 objective.
import numpy as np
from scipy import linalg, optimize

def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def load_split(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
    H = 64
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]
    tot_out = np.sqrt(np.sum(W_hh**2, axis=0) + np.sum(V**2, axis=0))
    S = np.where(tot_out < 20)[0]
    L = np.where(tot_out >= 20)[0]
    r_L = sigmoid(b_ir[L] + b_hr[L])
    z_L = sigmoid(b_iz[L] + b_hz[L])
    M_L = np.diag(z_L) + np.diag((1.0 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_L = np.diag(1.0 - z_L) @ W_in[L]
    d_L = (1.0 - z_L) * (b_in[L] + r_L * b_hn[L])
    P = linalg.solve_discrete_lyapunov(M_L, B_L @ B_L.T)
    evals, evecs = np.linalg.eigh(P)
    U = evecs[:, np.argsort(evals)[::-1][:16]]
    return dict(
        S=S, L=L, U=U,
        M=U.T @ M_L @ U, B=U.T @ B_L, d=U.T @ d_L,
        W_ir_S=W_ir[S], W_iz_S=W_iz[S], W_in_S=W_in[S],
        W_hr_SS=W_hr[np.ix_(S, S)], W_hz_SS=W_hz[np.ix_(S, S)], W_hn_SS=W_hn[np.ix_(S, S)],
        W_hr_Su=W_hr[np.ix_(S, L)] @ U, W_hz_Su=W_hz[np.ix_(S, L)] @ U, W_hn_Su=W_hn[np.ix_(S, L)] @ U,
        b_ir_S=b_ir[S], b_hr_S=b_hr[S], b_iz_S=b_iz[S], b_hz_S=b_hz[S],
        b_in_S=b_in[S], b_hn_S=b_hn[S],
        V_S=V[:, S], V_u=V[:, L] @ U, c=c,
    )

A = load_split('A')
B = load_split('B')

def ctrl_mat(M, Bm, steps=16):
    cols, cur = [], Bm
    for _ in range(steps):
        cols.append(cur)
        cur = M @ cur
    return np.hstack(cols)

T_AB = np.linalg.lstsq(ctrl_mat(A['M'], A['B']).T, ctrl_mat(B['M'], B['B']).T, rcond=None)[0].T
M16_raw, B16_raw, d16_raw = A['M'], A['B'], A['d']
C_A_V_raw = A['V_u']
C_A_S_raw = np.vstack([A['W_hr_Su'], A['W_hz_Su'], A['W_hn_Su']])
C_B_V_raw = B['V_u'] @ T_AB
C_B_S_raw = np.vstack([B['W_hr_Su'] @ T_AB, B['W_hz_Su'] @ T_AB, B['W_hn_Su'] @ T_AB])

# Exact analytical input-law kernels
T_len = 256
var_012 = np.mean((np.arange(-64, 65) / 64.0)**2)
renew = np.zeros(T_len); renew[0] = 1.0
for t in range(1, T_len):
    lo, hi = max(0, t - 48), t - 8
    if hi >= lo:
        renew[t] = np.sum(renew[lo:hi+1]) / 41.0
p_same_012 = np.zeros((T_len, T_len))
for s in range(T_len):
    for t in range(s, T_len):
        u = np.arange(s + 1); d = t - u
        prob_gt = np.where(d < 8, 1.0, np.where(d >= 48, 0.0, (48.0 - d) / 41.0))
        val = np.dot(renew[:s+1], prob_gt)
        p_same_012[s, t] = p_same_012[t, s] = val

ks = np.arange(16, 65)
var_345 = np.mean(ks * (ks + 1) / (3.0 * 64.0**2))

p_st = np.zeros((T_len, 4)); p_st[0] = [23/24, 1/72, 1/72, 1/72]
P_tr = np.array([[23/24, 1/72, 1/72, 1/72],
                 [23/24, 1/72, 1/72, 1/72],
                 [0.0,   1.0,  0.0,  0.0 ],
                 [0.0,   0.0,  1.0,  0.0 ]])
for t in range(1, T_len):
    p_st[t] = p_st[t-1] @ P_tr
p_same_67 = np.zeros((T_len, T_len))
for s in range(T_len):
    p_same_67[s, s] = p_st[s, 1] + p_st[s, 2] + p_st[s, 3]
    if s + 1 < T_len: p_same_67[s, s+1] = p_same_67[s+1, s] = p_st[s, 2] + p_st[s, 3]
    if s + 2 < T_len: p_same_67[s, s+2] = p_same_67[s+2, s] = p_st[s, 3]
Ea2_67 = np.mean((np.arange(32, 65) / 64.0)**2)
R67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])

# Steady-state lag-0 input covariance matrix R_x0 (8x8)
R_x0 = np.zeros((8, 8))
R_x0[0,0] = R_x0[1,1] = R_x0[2,2] = var_012
R_x0[3,3] = R_x0[4,4] = R_x0[5,5] = var_345
R_x0[6:8, 6:8] = p_same_67[-1, -1] * R67

def build_G(w_t):
    G012 = np.zeros((T_len, T_len))
    G345 = np.zeros((T_len, T_len))
    G67  = np.zeros((T_len, T_len))
    Gd   = np.zeros((T_len, T_len))
    for t in range(T_len):
        wt = w_t[t]
        if wt == 0: continue
        rev = slice(t, None, -1)
        G012[:t+1, :t+1] += wt * var_012 * p_same_012[rev, rev]
        G67[:t+1, :t+1]  += wt * p_same_67[rev, rev]
        Gd[:t+1, :t+1]   += wt
        G345[np.arange(t+1), np.arange(t+1)] += wt * var_345
    return G012, G345, G67, Gd

w_all = np.ones(T_len) / T_len
w_q4  = np.zeros(T_len); w_q4[192:] = 1.0 / 64.0
G_all = build_G(w_all)
G_q4  = build_G(w_q4)
G_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(G_all, G_q4))

def impulse_tensors(M, Bm, d):
    n = M.shape[0]
    F = np.empty((T_len, n, 9))
    cur = np.hstack([Bm, d[:, None]])
    for k in range(T_len):
        F[k] = cur
        cur = M @ cur
    return F

def cross_gram(F1, F2, G_tuple):
    G012, G345, G67, Gd = G_tuple
    n1, n2 = F1.shape[1], F2.shape[1]
    P = np.zeros((n1, n2))
    for c in range(3):
        P += F1[:, :, c].T @ (G012 @ F2[:, :, c])
    g345 = np.diag(G345)[:, None]
    for c in range(3, 6):
        P += F1[:, :, c].T @ (g345 * F2[:, :, c])
    F1_6, F1_7 = F1[:, :, 6], F1[:, :, 7]
    F2_6, F2_7 = F2[:, :, 6], F2[:, :, 7]
    G67_F2_6 = G67 @ F2_6
    G67_F2_7 = G67 @ F2_7
    P += R67[0, 0] * (F1_6.T @ G67_F2_6) + R67[0, 1] * (F1_6.T @ G67_F2_7 + F1_7.T @ G67_F2_6) + R67[1, 1] * (F1_7.T @ G67_F2_7)
    P += F1[:, :, 8].T @ (Gd @ F2[:, :, 8])
    return P

# Whiten 16-D core by exact P11_all
F16_raw = impulse_tensors(M16_raw, B16_raw, d16_raw)
P11_raw = cross_gram(F16_raw, F16_raw, G_all)
Lp = linalg.cholesky(P11_raw, lower=True)
Lp_inv = linalg.inv(Lp)

M16 = Lp_inv @ M16_raw @ Lp
B16 = Lp_inv @ B16_raw
d16 = Lp_inv @ d16_raw
C_A_V = C_A_V_raw @ Lp
C_A_S = C_A_S_raw @ Lp
C_B_V = C_B_V_raw @ Lp
C_B_S = C_B_S_raw @ Lp
C_all = np.vstack([C_A_V, C_A_S, C_B_V, C_B_S])

F16 = impulse_tensors(M16, B16, d16)
P11_all = cross_gram(F16, F16, G_all)
P11_q4  = cross_gram(F16, F16, G_q4)
P11_mix = cross_gram(F16, F16, G_mix)

# 1. Pure weight-based analytical per-row sensitivity of S_A and S_B gates!
# For unit i in S:
#   Estimate Gaussian expectation of sig'(u) and tanh'(u) using exact Gauss-Hermite quadrature on u ~ N(b, var_u),
#   where var_u = W_i R_x0 W_i^T + W_h_Su P11_all W_h_Su^T + 0.25 * ||W_h_SS[i,:]||^2 (assuming h_S unit var ~ 0.25).
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_w = gh_w / np.sqrt(np.pi)
gh_z = np.sqrt(2.0) * gh_x

def expected_sig_and_d(mu, std):
    u = mu[:, None] + std[:, None] * gh_z[None, :]
    s = sigmoid(u)
    return (s @ gh_w), ((s * (1.0 - s)) @ gh_w)

def expected_dtanh(mu, std):
    u = mu[:, None] + std[:, None] * gh_z[None, :]
    t = np.tanh(u)
    return ((1.0 - t**2) @ gh_w), ((t**2) @ gh_w)

def s_gate_weights(D, C_Su_w, label):
    nS = len(D['S'])
    W_hr_Su, W_hz_Su, W_hn_Su = C_Su_w[:nS], C_Su_w[nS:2*nS], C_Su_w[2*nS:]
    b_r = D['b_ir_S'] + D['b_hr_S']
    b_z = D['b_iz_S'] + D['b_hz_S']
    # Pre-activation stds (purely from weights + analytical R_x0 + P11_all=I, assuming Var(h_S) ~ 0.25*I)
    hS_var = 0.25
    std_r = np.sqrt(np.sum((D['W_ir_S'] @ R_x0) * D['W_ir_S'], axis=1) + np.sum(W_hr_Su**2, axis=1) + hS_var * np.sum(D['W_hr_SS']**2, axis=1))
    std_z = np.sqrt(np.sum((D['W_iz_S'] @ R_x0) * D['W_iz_S'], axis=1) + np.sum(W_hz_Su**2, axis=1) + hS_var * np.sum(D['W_hz_SS']**2, axis=1))
    # RMS of (W_hn h_{t-1} + b_hn)
    rms_hn = np.sqrt(np.sum(W_hn_Su**2, axis=1) + hS_var * np.sum(D['W_hn_SS']**2, axis=1) + D['b_hn_S']**2)
    r_bar, dr_bar = expected_sig_and_d(b_r, std_r)
    z_bar, dz_bar = expected_sig_and_d(b_z, std_z)
    std_n = np.sqrt(np.sum((D['W_in_S'] @ R_x0) * D['W_in_S'], axis=1) + (r_bar**2) * (rms_hn**2))
    mu_n = D['b_in_S'] + r_bar * D['b_hn_S']
    dn_bar, n2_bar = expected_dtanh(mu_n, std_n)

    # Nominal linearized state transition matrix A_SS of S block:
    # dh_t/dh_{t-1} = diag(z_bar) + diag((1-z_bar) * dn_bar * r_bar) W_hn_SS
    #               + diag(dz_bar * delta_hn) W_hz_SS [zero mean in expectation]
    #               + diag((1-z_bar) * dn_bar * dr_bar * hn) W_hr_SS [zero mean]
    A_SS = np.diag(z_bar) + np.diag((1.0 - z_bar) * dn_bar * r_bar) @ D['W_hn_SS']
    rho_SS = np.max(np.abs(np.linalg.eigvals(A_SS)))
    # Compute observability Gramian Q_SS of (A_SS, V_S) to capture BOTH direct V_S and recurrent amplification!
    # Also include stochastic Jacobian variance from W_hr_SS, W_hz_SS gently if rho < 0.98
    if rho_SS < 0.98:
        Q_SS = linalg.solve_discrete_lyapunov(A_SS.T, D['V_S'].T @ D['V_S'])
        # Also include low-frequency (DC) gain ||V_S (I - A_SS)^{-1} e_i|| since L-block errors are temporally correlated!
        G_dc = D['V_S'] @ linalg.inv(np.eye(nS) - A_SS)
        s_white = np.sqrt(np.diag(Q_SS))
        s_dc = np.linalg.norm(G_dc, axis=0)
        # Geometric blend of white-noise H2 gain and DC gain (since L errors have both slow and fast components!)
        s_unit = np.sqrt(0.5 * s_white**2 + 0.5 * s_dc**2)
    else:
        s_unit = np.linalg.norm(D['V_S'], axis=0) / np.maximum(0.1, 1.0 - z_bar)
        s_white, s_dc = s_unit, s_unit

    # Per-gate sensitivity: how much a unit error in (u_r, u_z, u_n) perturbs h_{S,i}(t) per step!
    # Note: s_unit ALREADY includes the 1/(1-z_bar) / 1/sqrt(1-z_bar^2) temporal accumulation of h_{S,i}!
    # So we multiply by the single-step injection gain:
    #   dh_i/du_{n,i} = (1 - z_bar) * dn_bar
    #   dh_i/du_{z,i} = dz_bar * rms(h_{t-1} - n_t) ~ dz_bar * sqrt(2 * n2_bar * (1 - z_bar)/(1 + z_bar) + ...)
    #     Wait: if h_{t-1} and n_t have correlation ~ z_bar? Actually rms(h_{t-1} - n_t) ~ sqrt(n2_bar * 2 / (1 + z_bar))
    #   dh_i/du_{r,i} = (1 - z_bar) * dn_bar * dr_bar * rms_hn
    rms_h_minus_n = np.sqrt(np.maximum(0.05, 2.0 * n2_bar / (1.0 + z_bar)))
    g_r = s_unit * (1.0 - z_bar) * dn_bar * dr_bar * rms_hn
    g_z = s_unit * dz_bar * rms_h_minus_n
    g_n = s_unit * (1.0 - z_bar) * dn_bar

    print(f"\n=== Analytical S-block sensitivities for {label} (rho(A_SS)={rho_SS:.4f}) ===")
    print(f"  ||g_r||={np.linalg.norm(g_r):.3f} (max={g_r.max():.3f}), ||g_z||={np.linalg.norm(g_z):.3f} (max={g_z.max():.3f}), ||g_n||={np.linalg.norm(g_n):.3f} (max={g_n.max():.3f})")
    print(f"  s_white range: [{s_white.min():.2f}, {s_white.max():.2f}], s_dc range: [{s_dc.min():.2f}, {s_dc.max():.2f}]")
    # Print top 5 most sensitive rows in (r, z, n)
    w_all_rows = np.concatenate([g_r, g_z, g_n])
    top = np.argsort(w_all_rows)[::-1][:8]
    gnames = ['r']*nS + ['z']*nS + ['n']*nS
    print("  Top 8 most sensitive gate rows:", [(f"{gnames[k]}[{k%nS}]", round(w_all_rows[k], 3)) for k in top])
    return w_all_rows

w_SA_rows = s_gate_weights(A, C_A_S, 'A')
w_SB_rows = s_gate_weights(B, C_B_S, 'B')

# Notice: these weights are ALREADY in OUTPUT UNITS (the same units as V_A and V_B, which have weight 1.0!!)!
# Let's check the total weighted norms of V_A, S_A, V_B, S_B in output units!
for nm, C_mat, rw in [('V_A', C_A_V, np.ones(4)),
                      ('S_A_sens', C_A_S, w_SA_rows),
                      ('V_B', C_B_V, np.ones(4)),
                      ('S_B_sens', C_B_S, w_SB_rows)]:
    Cw = rw[:, None] * C_mat
    print(f"  Output-unit weighted H2 norm of {nm:8s}: {np.sqrt(np.trace(Cw @ P11_all @ Cw.T)):.4f}")

# Build the physics-weighted objective matrix W_phys = C_phys^T C_phys!
# Normalize A and B by their respective analytical total output RMS estimates (approx sqrt(V_L_rms^2 + ||V_S||^2 * 0.25))?
# Look: V_A_L rms = 1.51, V_B_L rms = 1.53 — almost identical! So 1.0 for both A and B is completely natural!
C_phys = np.vstack([
    C_A_V,
    w_SA_rows[:, None] * C_A_S,
    C_B_V,
    w_SB_rows[:, None] * C_B_S,
])
W_phys = C_phys.T @ C_phys  # 16x16 PSD
# Take square root L_W (16x16) via eigh so L_W @ L_W.T = W_phys (zero-cancellation factor!)
ev_w, ec_w = np.linalg.eigh(W_phys)
L_W = ec_w * np.sqrt(np.maximum(0.0, ev_w))[None, :]  # W_phys = L_W @ L_W.T, so L_W.T @ v gives norm^2 = v^T W_phys v

# 2. Gauge-free 7 x (2x2) companion block parameterization of M_r (r=14) + zero-cancellation objective & gradient!
# Each 2x2 block k (k=0..6) has M_block = [[t_k, -d_k], [1, 0]], parameterized cleanly via unconstrained (u_k, v_k):
#   d_k = 0.995 * tanh(v_k)            in (-0.995, 0.995)
#   t_k = (1 + d_k) * 0.998 * tanh(u_k)  => strictly satisfies Schur-Cohn |t_k| < 1 + d_k and |d_k| < 1!
# Wait: for two real eigenvalues near 0.985 and 0.934, d = 0.920, t = 1.919, 1+d = 1.920, so t/(1+d) = 0.9994!
# Let's use 0.9999 instead of 0.998 (or 0.9995 on d_k and 0.9999 on t_k) so eigenvalues up to 0.999 are easily represented!
# Even simpler: keep (t_k, d_k) directly with box bounds or barrier? Actually direct (t_k, d_k) with tanh mapping
#   d_k = 0.999 * tanh(v_k)
#   t_k = (1 + d_k) * 0.9998 * tanh(u_k)
# is smooth, globally stable (EVERY parameter vector gives rho(Mr) < 0.9999!), and exact!

def unpack_modal(params):
    # params: 14 (u_0..6, v_0..6) + 14*9 (Bd) = 140 params!
    uv = params[:14].reshape(7, 2)
    u = uv[:, 0]
    v = uv[:, 1]
    d_blk = 0.999 * np.tanh(v)
    t_blk = (1.0 + d_blk) * 0.9998 * np.tanh(u)
    Mr = np.zeros((14, 14))
    for k in range(7):
        Mr[2*k, 2*k]     = t_blk[k]
        Mr[2*k, 2*k + 1] = -d_blk[k]
        Mr[2*k + 1, 2*k] = 1.0
    Bd = params[14:].reshape(14, 9)
    return Mr, Bd, u, v, t_blk, d_blk

def apply_G_to_F(F_arr, G_tuple):
    # Applies the symmetric operator G to F_arr of shape (T, m, 9), returning (T, m, 9)
    G012, G345, G67, Gd = G_tuple
    out = np.empty_like(F_arr)
    for c in range(3):
        out[:, :, c] = G012 @ F_arr[:, :, c]
    g345 = np.diag(G345)[:, None]
    for c in range(3, 6):
        out[:, :, c] = g345 * F_arr[:, :, c]
    G6 = G67 @ F_arr[:, :, 6]
    G7 = G67 @ F_arr[:, :, 7]
    out[:, :, 6] = R67[0, 0] * G6 + R67[0, 1] * G7
    out[:, :, 7] = R67[1, 0] * G6 + R67[1, 1] * G7
    out[:, :, 8] = Gd @ F_arr[:, :, 8]
    return out

def modal_obj_and_grad(params, G_tuple, L_W_mat):
    Mr, Bd, u, v, t_blk, d_blk = unpack_modal(params)
    # Fast block-2x2 recurrence for Fr[k] = Mr^k @ Bd!
    Fr = np.empty((T_len, 14, 9))
    cur = Bd.copy()
    for k in range(T_len):
        Fr[k] = cur
        # Apply 7 independent 2x2 companion blocks!
        nxt = np.empty_like(cur)
        nxt[0::2] = t_blk[:, None] * cur[0::2] - d_blk[:, None] * cur[1::2]
        nxt[1::2] = cur[0::2]
        cur = nxt

    P12 = cross_gram(F16, Fr, G_tuple)
    P22 = cross_gram(Fr, Fr, G_tuple)
    try:
        K = linalg.solve(P22, P12.T, assume_a='pos').T  # 16 x 14
    except linalg.LinAlgError:
        return 1e6, np.zeros_like(params)

    # Zero-cancellation residual: dF_raw[k] = F16[k] - K @ Fr[k], then multiply by L_W_mat.T
    # dF_w[k] = (L_W_mat.T @ F16[k]) - (L_W_mat.T @ K) @ Fr[k]
    LW_T = L_W_mat.T           # 16 x 16
    LW_K = LW_T @ K            # 16 x 14
    # E = einsum('ij,tjc->tic', LW_T, F16) - einsum('ij,tjc->tic', LW_K, Fr)
    Res = np.einsum('ij,tjc->tic', LW_T, F16) - np.einsum('ij,tjc->tic', LW_K, Fr)  # (T, 16, 9)
    G_Res = apply_G_to_F(Res, G_tuple)  # (T, 16, 9)
    val = float(np.sum(Res * G_Res))

    # Gradient w.r.t. Fr: -2 * (LW_K)^T @ G_Res  (exact by envelope theorem, zero cancellation!)
    dFr = -2.0 * np.einsum('ji,tjc->tic', LW_K, G_Res)  # (T, 14, 9)

    # Backprop through 2x2 companion block recurrence!
    dt = np.zeros(7)
    dd = np.zeros(7)
    adj = dFr[T_len - 1].copy()
    for k in range(T_len - 1, 0, -1):
        prev = Fr[k - 1]
        a_even = adj[0::2]  # (7, 9)
        a_odd  = adj[1::2]  # (7, 9)
        dt += np.sum(a_even * prev[0::2], axis=1)
        dd -= np.sum(a_even * prev[1::2], axis=1)
        nxt_adj = np.empty_like(adj)
        nxt_adj[0::2] = t_blk[:, None] * a_even + a_odd
        nxt_adj[1::2] = -d_blk[:, None] * a_even
        adj = nxt_adj + dFr[k - 1]
    dBd = adj

    # Chain rule from (t_blk, d_blk) to (u, v)
    # t_blk = (1 + d_blk) * 0.9998 * tanh(u)
    # d_blk = 0.999 * tanh(v)
    sech2_u = 1.0 - np.tanh(u)**2
    sech2_v = 1.0 - np.tanh(v)**2
    du = dt * (1.0 + d_blk) * 0.9998 * sech2_u
    dv = (dd + dt * 0.9998 * np.tanh(u)) * 0.999 * sech2_v

    duv = np.stack([du, dv], axis=1).ravel()
    return val, np.concatenate([duv, dBd.ravel()])

# Convert any 14x14 stable (Mr, Br, dr) into the 7 x (2x2) companion parameterization!
def init_modal_from_sys(Mr_in, Br_in, dr_in):
    # Real Schur form -> pair up 2x2 blocks and real eigenvalues into 7 (2x2) blocks
    T_sc, Z_sc = linalg.schur(Mr_in, output='real')
    # Extract eigenvalues: group complex pairs and pair up real eigenvalues
    eigs = np.linalg.eigvals(Mr_in)
    # Separate real and complex pairs cleanly
    reals = sorted([e.real for e in eigs if abs(e.imag) < 1e-10], reverse=True)
    cpx = []
    used = [False] * len(eigs)
    for i, e in enumerate(eigs):
        if used[i] or abs(e.imag) < 1e-10: continue
        # find conjugate
        best_j = -1; best_d = 1e9
        for j in range(i+1, len(eigs)):
            if not used[j] and abs(eigs[j] - np.conj(e)) < best_d:
                best_d = abs(eigs[j] - np.conj(e)); best_j = j
        used[i] = used[best_j] = True
        cpx.append((e.real, abs(e.imag)))
    pairs = []
    for re, im in cpx:
        pairs.append((2.0 * re, re*re + im*im))  # trace, det
    for k in range(0, len(reals), 2):
        r1, r2 = reals[k], reals[k+1]
        pairs.append((r1 + r2, r1 * r2))
    assert len(pairs) == 7

    # Transform Bd into companion coordinates via Sylvester / eigen-projection or least-squares on impulse responses!
    uv = np.zeros((7, 2))
    Mr_c = np.zeros((14, 14))
    for k, (tk, dk) in enumerate(pairs):
        dk_c = np.clip(dk, -0.998, 0.998)
        tk_c = np.clip(tk, -(1 + dk_c)*0.9995, (1 + dk_c)*0.9995)
        uv[k, 1] = np.arctanh(dk_c / 0.999)
        uv[k, 0] = np.arctanh(tk_c / ((1.0 + dk_c) * 0.9998))
        Mr_c[2*k, 2*k] = tk_c
        Mr_c[2*k, 2*k+1] = -dk_c
        Mr_c[2*k+1, 2*k] = 1.0
    # Find similarity transform S such that Mr_c @ S = S @ Mr_in (using eigenvectors or slightly perturbed Sylvester!)
    # Even simpler: solve min ||M_c S - S M_in||^2 with random RHS, OR eigendecompose both!
    # Since eigenvalues match, solve via exact real eigenbasis!
    evals_in, V_in = np.linalg.eig(Mr_in)
    evals_c, V_c = np.linalg.eig(Mr_c)
    # Match eigenvalues one-to-one
    perm = []
    avail = list(range(14))
    for e in evals_in:
        best_j = min(avail, key=lambda j: abs(evals_c[j] - e))
        perm.append(best_j)
        avail.remove(best_j)
    V_c_m = V_c[:, perm]
    # Make sure conjugate pairs get conjugate columns
    S = (V_c_m @ np.linalg.inv(V_in)).real
    if np.linalg.norm(Mr_c @ S - S @ Mr_in) > 1e-4:
        # Fallback: random Bd init matched via Krylov? No, let's check residual!
        print("  Warning: modal similarity residual =", np.linalg.norm(Mr_c @ S - S @ Mr_in))
    Bd_c = S @ np.hstack([Br_in, dr_in[:, None]])
    return np.concatenate([uv.ravel(), Bd_c.ravel()])

# Initialize from BT(P11_all, Q_phys)
Q_phys = linalg.solve_discrete_lyapunov(M16.T, W_phys)
ev_q, ec_q = np.linalg.eigh(Q_phys)
U_q = ec_q[:, np.argsort(ev_q)[::-1]]
Mr0 = U_q[:, :14].T @ M16 @ U_q[:, :14]
Br0 = U_q[:, :14].T @ B16
dr0 = U_q[:, :14].T @ d16

p0 = init_modal_from_sys(Mr0, Br0, dr0)
v0, g0 = modal_obj_and_grad(p0, G_mix, L_W)

# Exact gradient check!
eps = 1e-7
max_gerr = 0.0
for idx in [0, 1, 6, 7, 13, 14, 50, 100, 139]:
    pp = p0.copy(); pp[idx] += eps
    pm = p0.copy(); pm[idx] -= eps
    vp, _ = modal_obj_and_grad(pp, G_mix, L_W)
    vm, _ = modal_obj_and_grad(pm, G_mix, L_W)
    fd = (vp - vm) / (2 * eps)
    rel = abs(fd - g0[idx]) / max(1e-12, abs(fd), abs(g0[idx]))
    max_gerr = max(max_gerr, rel)
print(f"\nZero-cancellation modal gradient check: max rel err = {max_gerr:.3e}, init obj = {v0:.6e}")

# Optimize with L-BFGS-B to full convergence!
res = optimize.minimize(
    modal_obj_and_grad, p0, args=(G_mix, L_W),
    method='L-BFGS-B', jac=True,
    options={'maxiter': 2000, 'ftol': 1e-15, 'gtol': 1e-12, 'maxcor': 30}
)
print(f"L-BFGS-B: success={res.success}, nit={res.nit}, obj {v0:.6e} -> {res.fun:.6e}, ||g||_inf={np.max(np.abs(res.jac)):.3e}")

Mr_opt, Bd_opt, _, _, _, _ = unpack_modal(res.x)
Br_opt, dr_opt = Bd_opt[:, :8], Bd_opt[:, 8]

# Report detailed analytical errors for BOTH raw blocks and sensitivity-weighted blocks!
Fr_opt = impulse_tensors(Mr_opt, Br_opt, dr_opt)
P12_mix = cross_gram(F16, Fr_opt, G_mix)
P22_mix = cross_gram(Fr_opt, Fr_opt, G_mix)
K_opt = linalg.solve(P22_mix, P12_mix.T, assume_a='pos').T
Cr_opt = C_all @ K_opt

def report_sys(label, Mr_s, Br_s, dr_s, Cr_s):
    Fr_s = impulse_tensors(Mr_s, Br_s, dr_s)
    P12_a = cross_gram(F16, Fr_s, G_all); P22_a = cross_gram(Fr_s, Fr_s, G_all)
    P12_q = cross_gram(F16, Fr_s, G_q4);  P22_q = cross_gram(Fr_s, Fr_s, G_q4)
    print(f"\n=== Analytical Error Report: {label} (rho={np.max(np.abs(np.linalg.eigvals(Mr_s))):.6f}) ===")
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    for nm, C0, sl, rw in [
        ('V_A (raw)',      C_A_V, slice(i0,i1), np.ones(4)),
        ('S_A (raw)',      C_A_S, slice(i1,i2), np.ones(48)),
        ('S_A (sens-wtd)', C_A_S, slice(i1,i2), w_SA_rows),
        ('V_B (raw)',      C_B_V, slice(i2,i3), np.ones(4)),
        ('S_B (raw)',      C_B_S, slice(i3,i4), np.ones(42)),
        ('S_B (sens-wtd)', C_B_S, slice(i3,i4), w_SB_rows),
    ]:
        C0w = rw[:, None] * C0
        C1w = rw[:, None] * Cr_s[sl]
        # Zero-cancellation error computation!
        R_a = np.einsum('ij,tjc->tic', C0w, F16) - np.einsum('ij,tjc->tic', C1w, Fr_s)
        e_a = float(np.sum(R_a * apply_G_to_F(R_a, G_all)))
        ref_a = float(np.trace(C0w @ P11_all @ C0w.T))
        e_q = float(np.sum(R_a * apply_G_to_F(R_a, G_q4)))
        ref_q = float(np.trace(C0w @ P11_q4 @ C0w.T))
        print(f"  {nm:15s}: abs_rms_all={np.sqrt(e_a):.5f} (rel={np.sqrt(e_a/ref_a):.5f}) | "
              f"abs_rms_q4={np.sqrt(e_q):.5f} (rel={np.sqrt(e_q/ref_q):.5f})")

# Compare BT init vs Modal Opt!
Fr0 = impulse_tensors(Mr0, Br0, dr0)
K0 = linalg.solve(cross_gram(Fr0, Fr0, G_mix), cross_gram(F16, Fr0, G_mix).T, assume_a='pos').T
report_sys("BT(ExactP, Q_phys) + C*", Mr0, Br0, dr0, C_all @ K0)
report_sys("Modal Opt-H2 (W_phys)", Mr_opt, Br_opt, dr_opt, Cr_opt)
