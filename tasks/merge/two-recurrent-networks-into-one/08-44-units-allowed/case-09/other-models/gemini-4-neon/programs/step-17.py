# WHY: Find the global optimum across normal-modal pole topologies for three clean weight-based analytical H2 objectives (W_bal, W_eq, W_mild) using exact analytical input-law Gramians (including lag-1 for S gates), and save cand_v3a/b/c.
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
w_lag_all = np.ones(T_len) / (T_len - 1); w_lag_all[-1] = 0.0
w_lag_q4  = np.zeros(T_len); w_lag_q4[191:255] = 1.0 / 64.0

G_all = build_G(w_all)
G_q4  = build_G(w_q4)
G_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(G_all, G_q4))
G_lag_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(build_G(w_lag_all), build_G(w_lag_q4)))

def factor_G(G_tuple):
    G012, G345, G67, Gd = G_tuple
    def sym_fac(M):
        ev, ec = np.linalg.eigh(M)
        ev = np.maximum(0.0, ev)
        return (ec * np.sqrt(ev)[None, :]).T
    return sym_fac(G012), np.sqrt(np.diag(G345)), sym_fac(G67), sym_fac(Gd), linalg.cholesky(R67, lower=True)

fac_all = factor_G(G_all)
fac_q4  = factor_G(G_q4)
fac_mix = factor_G(G_mix)
fac_lag = factor_G(G_lag_mix)

def impulse_tensors(M, Bm, d):
    n = M.shape[0]
    F = np.empty((T_len, n, 9))
    cur = np.hstack([Bm, d[:, None]])
    for k in range(T_len):
        F[k] = cur
        cur = M @ cur
    return F

def to_Y(F, fac):
    S012, S345, S67, Sd, L67 = fac
    blocks = []
    for c in range(3): blocks.append((S012 @ F[:, :, c]).T)
    for c in range(3, 6): blocks.append((S345[:, None] * F[:, :, c]).T)
    F6 = L67[0, 0] * F[:, :, 6] + L67[1, 0] * F[:, :, 7]
    F7 = L67[0, 1] * F[:, :, 6] + L67[1, 1] * F[:, :, 7]
    blocks.append((S67 @ F6).T); blocks.append((S67 @ F7).T)
    blocks.append((Sd @ F[:, :, 8]).T)
    return np.hstack(blocks)

def from_dY(dY, fac):
    S012, S345, S67, Sd, L67 = fac
    n = dY.shape[0]
    dF = np.empty((T_len, n, 9))
    m012, m67, md = S012.shape[0], S67.shape[0], Sd.shape[0]
    off = 0
    for c in range(3): dF[:, :, c] = S012.T @ dY[:, off:off+m012].T; off += m012
    for c in range(3, 6): dF[:, :, c] = S345[:, None] * dY[:, off:off+T_len].T; off += T_len
    dF6 = S67.T @ dY[:, off:off+m67].T; off += m67
    dF7 = S67.T @ dY[:, off:off+m67].T; off += m67
    dF[:, :, 6] = L67[0, 0] * dF6 + L67[0, 1] * dF7
    dF[:, :, 7] = L67[1, 0] * dF6 + L67[1, 1] * dF7
    dF[:, :, 8] = Sd.T @ dY[:, off:off+md].T
    return dF

# Whiten 16-D core
F16_raw = impulse_tensors(M16_raw, B16_raw, d16_raw)
Y16_raw_all = to_Y(F16_raw, fac_all)
Lp = linalg.cholesky(Y16_raw_all @ Y16_raw_all.T, lower=True)
Lp_inv = linalg.inv(Lp)
M16 = Lp_inv @ M16_raw @ Lp
B16 = Lp_inv @ B16_raw
d16 = Lp_inv @ d16_raw
C_A_V = C_A_V_raw @ Lp; C_A_S = C_A_S_raw @ Lp
C_B_V = C_B_V_raw @ Lp; C_B_S = C_B_S_raw @ Lp
C_all = np.vstack([C_A_V, C_A_S, C_B_V, C_B_S])

F16 = impulse_tensors(M16, B16, d16)
Y16_all = to_Y(F16, fac_all)
Y16_q4  = to_Y(F16, fac_q4)
Y16_mix = to_Y(F16, fac_mix)
Y16_lag = to_Y(F16, fac_lag)
P11_all = Y16_all @ Y16_all.T

# Build the three clean weight-based objectives!
rms_VA = np.sqrt(np.trace(C_A_V @ P11_all @ C_A_V.T))
rms_VB = np.sqrt(np.trace(C_B_V @ P11_all @ C_B_V.T))
rms_SA = np.sqrt(np.trace(C_A_S @ P11_all @ C_A_S.T))
rms_SB = np.sqrt(np.trace(C_B_S @ P11_all @ C_B_S.T))

# 1. W_bal: (1.5, 1.0, 1.5, 1.0)
C_bal = np.vstack([(1.5/rms_VA)*C_A_V, (1.0/rms_SA)*C_A_S, (1.5/rms_VB)*C_B_V, (1.0/rms_SB)*C_B_S])
W_bal = C_bal.T @ C_bal

# 2. W_eq: (1.0, 1.25, 1.0, 1.5) -> give slightly more relative budget to S_B (which had 2x higher error) & S_A, purely balanced by unit/norm ratios?
# Wait: keep W_eq strictly principled and symmetric across A & B (ZERO tuning on EXECUTE scores!):
# Pure equal relative weighting (1.0, 1.0, 1.0, 1.0) across the four readout blocks!
C_eq = np.vstack([(1.0/rms_VA)*C_A_V, (1.0/rms_SA)*C_A_S, (1.0/rms_VB)*C_B_V, (1.0/rms_SB)*C_B_S])
W_eq = C_eq.T @ C_eq

# 3. W_mild: direct single-step weight-norm gate sensitivity WITHOUT (I - A_SS)^{-1} inversion blowup!
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_w = gh_w / np.sqrt(np.pi); gh_z = np.sqrt(2.0) * gh_x
def exp_sig_d(mu, std):
    u = mu[:, None] + std[:, None] * gh_z[None, :]
    s = sigmoid(u)
    return (s @ gh_w), ((s * (1.0 - s)) @ gh_w)
def exp_dtanh(mu, std):
    u = mu[:, None] + std[:, None] * gh_z[None, :]
    t = np.tanh(u)
    return ((1.0 - t**2) @ gh_w), ((t**2) @ gh_w)

def mild_gate_weights(D, C_Su):
    nS = len(D['S'])
    W_hr, W_hz, W_hn = C_Su[:nS], C_Su[nS:2*nS], C_Su[2*nS:]
    b_r = D['b_ir_S'] + D['b_hr_S']; b_z = D['b_iz_S'] + D['b_hz_S']
    hS_var = 0.25
    std_r = np.sqrt(np.sum((D['W_ir_S'] @ R_x0) * D['W_ir_S'], axis=1) + np.sum(W_hr**2, axis=1) + hS_var * np.sum(D['W_hr_SS']**2, axis=1))
    std_z = np.sqrt(np.sum((D['W_iz_S'] @ R_x0) * D['W_iz_S'], axis=1) + np.sum(W_hz**2, axis=1) + hS_var * np.sum(D['W_hz_SS']**2, axis=1))
    rms_hn = np.sqrt(np.sum(W_hn**2, axis=1) + hS_var * np.sum(D['W_hn_SS']**2, axis=1) + D['b_hn_S']**2)
    r_bar, dr_bar = exp_sig_d(b_r, std_r)
    z_bar, dz_bar = exp_sig_d(b_z, std_z)
    std_n = np.sqrt(np.sum((D['W_in_S'] @ R_x0) * D['W_in_S'], axis=1) + (r_bar**2) * (rms_hn**2))
    dn_bar, n2_bar = exp_dtanh(D['b_in_S'] + r_bar * D['b_hn_S'], std_n)
    # Direct unit importance = sqrt(||V_S[:, i]||^2 + 0.25 * ||W_h_SS[:, i]||^2), mild range [1..2.5], NO inverse blowup!
    v_norm = np.linalg.norm(D['V_S'], axis=0)
    ss_out = np.sqrt(np.sum(D['W_hr_SS']**2, axis=0) + np.sum(D['W_hz_SS']**2, axis=0) + np.sum(D['W_hn_SS']**2, axis=0))
    u_imp = np.sqrt(v_norm**2 + 0.25 * ss_out**2)
    # Single-step to steady-state mild temporal factor sqrt(1/(1 - z_bar^2)) (white-noise RMS gain of leaky unit, bounded ~[1..2])
    t_gain = 1.0 / np.sqrt(1.0 - z_bar**2)
    rms_h_minus_n = np.sqrt(np.maximum(0.05, 2.0 * n2_bar / (1.0 + z_bar)))
    g_r = u_imp * t_gain * (1.0 - z_bar) * dn_bar * dr_bar * rms_hn
    g_z = u_imp * t_gain * dz_bar * rms_h_minus_n
    g_n = u_imp * t_gain * (1.0 - z_bar) * dn_bar
    return np.concatenate([g_r, g_z, g_n])

gm_A = mild_gate_weights(A, C_A_S)
gm_B = mild_gate_weights(B, C_B_S)
print(f"Mild gate weight ranges: A=[{gm_A.min():.3f}, {gm_A.max():.3f}], B=[{gm_B.min():.3f}, {gm_B.max():.3f}]")
C_mild_SA = gm_A[:, None] * C_A_S
C_mild_SB = gm_B[:, None] * C_B_S
rms_mSA = np.sqrt(np.trace(C_mild_SA @ P11_all @ C_mild_SA.T))
rms_mSB = np.sqrt(np.trace(C_mild_SB @ P11_all @ C_mild_SB.T))
print(f"Mild S RMS (output units): A={rms_mSA:.3f} (vs V_A={rms_VA:.3f}), B={rms_mSB:.3f} (vs V_B={rms_VB:.3f})")
C_mild = np.vstack([(1.0/rms_VA)*C_A_V, (1.0/rms_mSA)*C_mild_SA, (1.0/rms_VB)*C_B_V, (1.0/rms_mSB)*C_mild_SB])
W_mild = C_mild.T @ C_mild

# Normal-modal utilities
def build_normal_modal(params, n_real, n_cpx):
    lams = 0.9995 * np.tanh(params[:n_real])
    uv = params[n_real:n_real + 2*n_cpx].reshape(n_cpx, 2)
    rads = 0.9995 * sigmoid(uv[:, 0])
    thetas = uv[:, 1]
    a_c = rads * np.cos(thetas); b_c = rads * np.sin(thetas)
    Bd = params[n_real + 2*n_cpx:].reshape(14, 9)
    return lams, a_c, b_c, Bd

def forward_normal_modal(params, n_real, n_cpx):
    lams, a_c, b_c, Bd = build_normal_modal(params, n_real, n_cpx)
    Fr = np.empty((T_len, 14, 9))
    ks_arr = np.arange(T_len)[:, None]
    if n_real > 0:
        pow_r = lams[None, :] ** ks_arr
        Fr[:, :n_real, :] = pow_r[:, :, None] * Bd[None, :n_real, :]
    if n_cpx > 0:
        z = a_c + 1j * b_c
        pow_z = z[None, :] ** ks_arr
        re_p = pow_z.real[:, :, None]; im_p = pow_z.imag[:, :, None]
        u0 = Bd[n_real::2][None, :, :]; v0 = Bd[n_real+1::2][None, :, :]
        Fr[:, n_real::2, :]   = re_p * u0 + im_p * v0
        Fr[:, n_real+1::2, :] = -im_p * u0 + re_p * v0
    return Fr

def backprop_normal_modal(params, n_real, n_cpx, dFr):
    lams, a_c, b_c, Bd = build_normal_modal(params, n_real, n_cpx)
    ks_arr = np.arange(T_len)[:, None]
    dBd = np.empty_like(Bd)
    dp_r = np.zeros(n_real)
    if n_real > 0:
        pow_r = lams[None, :] ** ks_arr
        dBd[:n_real, :] = np.einsum('ti,tic->ic', pow_r, dFr[:, :n_real, :])
        dpow = np.zeros_like(pow_r)
        dpow[1:, :] = ks_arr[1:, :] * (lams[None, :] ** (ks_arr[1:, :] - 1))
        dlam = np.einsum('ti,ic,tic->i', dpow, Bd[:n_real, :], dFr[:, :n_real, :])
        dp_r = dlam * 0.9995 * (1.0 - np.tanh(params[:n_real])**2)
    duv = np.zeros((n_cpx, 2))
    if n_cpx > 0:
        z = a_c + 1j * b_c
        pow_z = z[None, :] ** ks_arr
        re_p, im_p = pow_z.real, pow_z.imag
        dFr_u, dFr_v = dFr[:, n_real::2, :], dFr[:, n_real+1::2, :]
        u0, v0 = Bd[n_real::2], Bd[n_real+1::2]
        dBd[n_real::2]   = np.einsum('ti,tic->ic', re_p, dFr_u) - np.einsum('ti,tic->ic', im_p, dFr_v)
        dBd[n_real+1::2] = np.einsum('ti,tic->ic', im_p, dFr_u) + np.einsum('ti,tic->ic', re_p, dFr_v)
        dre = np.einsum('ic,tic->ti', u0, dFr_u) + np.einsum('ic,tic->ti', v0, dFr_v)
        dim = np.einsum('ic,tic->ti', v0, dFr_u) - np.einsum('ic,tic->ti', u0, dFr_v)
        dpow_z = np.zeros_like(pow_z)
        dpow_z[1:, :] = ks_arr[1:, :] * (z[None, :] ** (ks_arr[1:, :] - 1))
        dz_cpx = np.sum((dre - 1j * dim) * dpow_z, axis=0)
        da, db = dz_cpx.real, -dz_cpx.imag
        uv = params[n_real:n_real + 2*n_cpx].reshape(n_cpx, 2)
        s_u = sigmoid(uv[:, 0]); rads = 0.9995 * s_u; th = uv[:, 1]
        drad = da * np.cos(th) + db * np.sin(th)
        dth  = -da * rads * np.sin(th) + db * rads * np.cos(th)
        duv[:, 0] = drad * 0.9995 * s_u * (1.0 - s_u)
        duv[:, 1] = dth
    return np.concatenate([dp_r, duv.ravel(), dBd.ravel()])

# Build diverse modal initializations from M16 eigenmodes + BT!
evals16, V16 = np.linalg.eig(M16)
reals16, cpx16, used = [], [], [False]*16
for i in range(16):
    if used[i]: continue
    if abs(evals16[i].imag) < 1e-10:
        reals16.append((evals16[i].real, V16[:, i].real)); used[i] = True
    else:
        j = min((k for k in range(i+1, 16) if not used[k]), key=lambda k: abs(evals16[k] - np.conj(evals16[i])))
        used[i] = used[j] = True
        e = evals16[i] if evals16[i].imag >= 0 else evals16[j]
        v = V16[:, i] if evals16[i].imag >= 0 else V16[:, j]
        cpx16.append((e.real, e.imag, v.real, v.imag))

def init_drop_M16(drop_spec):
    keep_r = list(range(len(reals16))); keep_c = list(range(len(cpx16)))
    if drop_spec[0] == 'cpx': keep_c.remove(drop_spec[1])
    elif drop_spec[0] == 'reals': keep_r.remove(drop_spec[1]); keep_r.remove(drop_spec[2])
    cols_all = []
    for r, vr in reals16: cols_all.append(vr / np.linalg.norm(vr))
    for a, b, vr, vi in cpx16:
        nrm = np.hypot(np.linalg.norm(vr), np.linalg.norm(vi))
        cols_all.append(vr / nrm); cols_all.append(vi / nrm)
    Bd_full = linalg.solve(np.column_stack(cols_all), np.hstack([B16, d16[:, None]]))
    p_r, uv, keep_idx = [], [], []
    for idx in keep_r:
        p_r.append(np.arctanh(np.clip(reals16[idx][0], -0.999, 0.999) / 0.9995)); keep_idx.append(idx)
    for idx in keep_c:
        a, b = cpx16[idx][0], cpx16[idx][1]
        rad = np.hypot(a, b); th = np.arctan2(b, a)
        uv.extend([np.log((rad/0.9995) / (1.0 - rad/0.9995)), th])
        base = len(reals16) + 2*idx; keep_idx.extend([base, base+1])
    return np.concatenate([np.array(p_r), np.array(uv), Bd_full[keep_idx].ravel()]), len(keep_r), len(keep_c)

def init_BT(W_mat):
    Q_m = linalg.solve_discrete_lyapunov(M16.T, W_mat)
    ev_q, ec_q = np.linalg.eigh(Q_m)
    U_q = ec_q[:, np.argsort(ev_q)[::-1]]
    Mr0 = U_q[:, :14].T @ M16 @ U_q[:, :14]
    Br0 = U_q[:, :14].T @ B16; dr0 = U_q[:, :14].T @ d16
    evals, V = np.linalg.eig(Mr0)
    reals, cpx, used = [], [], [False]*14
    for i in range(14):
        if used[i]: continue
        if abs(evals[i].imag) < 1e-10:
            reals.append((evals[i].real, V[:, i].real)); used[i] = True
        else:
            j = min((k for k in range(i+1, 14) if not used[k]), key=lambda k: abs(evals[k] - np.conj(evals[i])))
            used[i] = used[j] = True
            e = evals[i] if evals[i].imag >= 0 else evals[j]
            v = V[:, i] if evals[i].imag >= 0 else V[:, j]
            cpx.append((e.real, e.imag, v.real, v.imag))
    cols, p_r, uv = [], [], []
    for lam, vr in reals:
        cols.append(vr / np.linalg.norm(vr))
        p_r.append(np.arctanh(np.clip(lam, -0.999, 0.999) / 0.9995))
    for a, b, vr, vi in cpx:
        nrm = np.hypot(np.linalg.norm(vr), np.linalg.norm(vi))
        cols.append(vr / nrm); cols.append(vi / nrm)
        rad = np.hypot(a, b); th = np.arctan2(b, a)
        uv.extend([np.log((rad/0.9995) / (1.0 - rad/0.9995)), th])
    Bd_mod = linalg.solve(np.column_stack(cols), np.hstack([Br0, dr0[:, None]]))
    return np.concatenate([np.array(p_r), np.array(uv), Bd_mod.ravel()]), len(reals), len(cpx)

def optimize_W(W_mat, label):
    ev_w, ec_w = np.linalg.eigh(W_mat)
    L_W = ec_w * np.sqrt(np.maximum(0.0, ev_w))[None, :]
    LW_T = L_W.T
    Z16 = LW_T @ Y16_mix

    def make_fn(nr, nc):
        def obj_grad(params):
            Fr = forward_normal_modal(params, nr, nc)
            Yr = to_Y(Fr, fac_mix)
            P12 = Y16_mix @ Yr.T
            P22 = Yr @ Yr.T
            K = linalg.solve(P22 + 1e-15*np.eye(14), P12.T, assume_a='pos').T
            LW_K = LW_T @ K
            R = Z16 - LW_K @ Yr
            val = float(np.sum(R * R))
            # Add tiny gauge-stabilizing unit-norm regularization ONLY on scale? No, BFGS handles it cleanly!
            dYr = -2.0 * (LW_K.T @ R)
            dFr = from_dY(dYr, fac_mix)
            return val, backprop_normal_modal(params, nr, nc, dFr)
        return obj_grad

    inits = [
        ("BT",          *init_BT(W_mat)),
        ("Drop cpx[1]", *init_drop_M16(('cpx', 1))),  # 0.621 (fastest!)
        ("Drop cpx[2]", *init_drop_M16(('cpx', 2))),  # 0.728
        ("Drop cpx[4]", *init_drop_M16(('cpx', 4))),  # 0.790
        ("Drop cpx[5]", *init_drop_M16(('cpx', 5))),  # 0.802
        ("Drop r[1,3]", *init_drop_M16(('reals', 1, 3))), # 0.681 & 0.904
    ]
    print(f"\n================ Optimizing {label} ================")
    best = None
    for nm, p0, nr, nc in inits:
        fn = make_fn(nr, nc)
        v0, _ = fn(p0)
        res = optimize.minimize(fn, p0, method='BFGS', jac=True, options={'maxiter': 800, 'gtol': 1e-10})
        print(f"  {nm:12s} (nr={nr}, nc={nc}): {v0:.6e} -> {res.fun:.6e} (nit={res.nit}, ||g||={np.max(np.abs(res.jac)):.2e})")
        if best is None or res.fun < best[0]:
            best = (res.fun, nm, res.x, nr, nc)

    # Polish winner with 1500 more BFGS iterations!
    b_obj, b_nm, b_x, b_nr, b_nc = best
    fn = make_fn(b_nr, b_nc)
    res2 = optimize.minimize(fn, b_x, method='BFGS', jac=True, options={'maxiter': 1500, 'gtol': 1e-12})
    print(f"  >> WINNER {b_nm} (nr={b_nr}, nc={b_nc}) polished: {b_obj:.6e} -> {res2.fun:.6e} (nit={res2.nit}, ||g||={np.max(np.abs(res2.jac)):.2e})")

    lams, a_c, b_c, Bd = build_normal_modal(res2.x, b_nr, b_nc)
    Mr = np.zeros((14, 14))
    for i in range(b_nr): Mr[i, i] = lams[i]
    for k in range(b_nc):
        i0 = b_nr + 2*k
        Mr[i0, i0] = a_c[k]; Mr[i0, i0+1] = b_c[k]
        Mr[i0+1, i0] = -b_c[k]; Mr[i0+1, i0+1] = a_c[k]
    Br, dr = Bd[:, :8], Bd[:, 8]

    # Exact optimal readout: use G_mix for V_A, V_B and G_lag_mix for S_A, S_B!
    Fr = impulse_tensors(Mr, Br, dr)
    Yr_m = to_Y(Fr, fac_mix)
    K_V = linalg.solve(Yr_m @ Yr_m.T, (Y16_mix @ Yr_m.T).T, assume_a='pos').T
    Yr_l = to_Y(Fr, fac_lag)
    K_S = linalg.solve(Yr_l @ Yr_l.T, (Y16_lag @ Yr_l.T).T, assume_a='pos').T
    Cr = np.vstack([C_A_V @ K_V, C_A_S @ K_S, C_B_V @ K_V, C_B_S @ K_S])

    # Report exact analytical relative errors on ALL and Q4!
    Yr_a = to_Y(Fr, fac_all); Yr_q = to_Y(Fr, fac_q4)
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    parts = []
    for rnm, C0, sl in [('V_A', C_A_V, slice(i0,i1)), ('S_A', C_A_S, slice(i1,i2)),
                        ('V_B', C_B_V, slice(i2,i3)), ('S_B', C_B_S, slice(i3,i4))]:
        ea = np.linalg.norm(C0 @ Y16_all - Cr[sl] @ Yr_a) / np.linalg.norm(C0 @ Y16_all)
        eq = np.linalg.norm(C0 @ Y16_q4  - Cr[sl] @ Yr_q) / np.linalg.norm(C0 @ Y16_q4)
        parts.append(f"{rnm}={ea:.5f}(q4:{eq:.5f})")
    print("  Analytical rel errs: " + " | ".join(parts) + f" | rho={np.max(np.abs(np.linalg.eigvals(Mr))):.5f}")
    return Mr, Br, dr, Cr

def save_candidate(path, Mr_s, Br_s, dr_s, Cr_s, alpha=1e-4):
    Fr_s = impulse_tensors(Mr_s, Br_s, dr_s)
    Yr_a = to_Y(Fr_s, fac_all)
    L22 = linalg.cholesky(Yr_a @ Yr_a.T, lower=True)
    L22_inv = linalg.inv(L22)
    Mw = L22_inv @ Mr_s @ L22; Bw = L22_inv @ Br_s; dw = L22_inv @ dr_s; Cw = Cr_s @ L22
    Ms, Zs = linalg.schur(Mw, output='real')
    Bs = Zs.T @ Bw; ds = Zs.T @ dw; Cs = (Cw @ Zs) / alpha

    b_r0, b_z0 = 2.0, 0.0
    r0, z0 = sigmoid(b_r0), sigmoid(b_z0)
    H, nL, nSA, nSB = 44, 14, 16, 14
    slL, slA, slB = slice(0, nL), slice(nL, nL+nSA), slice(nL+nSA, H)
    W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
    W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
    b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
    b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
    V_out = np.zeros((8, H)); c_out = np.zeros(8)

    b_ir[slL] = b_r0; b_iz[slL] = b_z0
    W_in[slL] = (alpha / (1.0 - z0)) * Bs
    b_in[slL] = (alpha / (1.0 - z0)) * ds
    W_hn[slL, slL] = (Ms - z0 * np.eye(nL)) / ((1.0 - z0) * r0)

    Cs_VA, Cs_SA, Cs_VB, Cs_SB = Cs[0:4], Cs[4:52], Cs[52:56], Cs[56:98]
    W_ir[slA] = A['W_ir_S']; W_iz[slA] = A['W_iz_S']; W_in[slA] = A['W_in_S']
    b_ir[slA] = A['b_ir_S']; b_hr[slA] = A['b_hr_S']
    b_iz[slA] = A['b_iz_S']; b_hz[slA] = A['b_hz_S']
    b_in[slA] = A['b_in_S']; b_hn[slA] = A['b_hn_S']
    W_hr[slA, slA] = A['W_hr_SS']; W_hz[slA, slA] = A['W_hz_SS']; W_hn[slA, slA] = A['W_hn_SS']
    W_hr[slA, slL] = Cs_SA[0:nSA]; W_hz[slA, slL] = Cs_SA[nSA:2*nSA]; W_hn[slA, slL] = Cs_SA[2*nSA:3*nSA]

    W_ir[slB] = B['W_ir_S']; W_iz[slB] = B['W_iz_S']; W_in[slB] = B['W_in_S']
    b_ir[slB] = B['b_ir_S']; b_hr[slB] = B['b_hr_S']
    b_iz[slB] = B['b_iz_S']; b_hz[slB] = B['b_hz_S']
    b_in[slB] = B['b_in_S']; b_hn[slB] = B['b_hn_S']
    W_hr[slB, slB] = B['W_hr_SS']; W_hz[slB, slB] = B['W_hz_SS']; W_hn[slB, slB] = B['W_hn_SS']
    W_hr[slB, slL] = Cs_SB[0:nSB]; W_hz[slB, slL] = Cs_SB[nSB:2*nSB]; W_hn[slB, slL] = Cs_SB[2*nSB:3*nSB]

    V_out[0:4, slL] = Cs_VA; V_out[0:4, slA] = A['V_S']; c_out[0:4] = A['c']
    V_out[4:8, slL] = Cs_VB; V_out[4:8, slB] = B['V_S']; c_out[4:8] = B['c']

    np.savez(path, W_ih=np.vstack([W_ir, W_iz, W_in]), W_hh=np.vstack([W_hr, W_hz, W_hn]),
             b_ih=np.concatenate([b_ir, b_iz, b_in]), b_hh=np.concatenate([b_hr, b_hz, b_hn]),
             V=V_out, c=c_out)
    print(f"  Saved {path}: max|W_hh|={np.max(np.abs(np.vstack([W_hr, W_hz, W_hn]))):.3e}, max|V|={np.max(np.abs(V_out)):.3e}")

for path, Wm, lbl in [('/work/cand_v3a.npz', W_bal,  'W_bal (1.5:1:1.5:1)'),
                      ('/work/cand_v3b.npz', W_eq,   'W_eq  (1:1:1:1)'),
                      ('/work/cand_v3c.npz', W_mild, 'W_mild (direct sens)')]:
    Mr, Br, dr, Cr = optimize_W(Wm, lbl)
    save_candidate(path, Mr, Br, dr, Cr)
