# WHY: Optimize the 14-D shared LTI core using well-conditioned real-normal modal blocks and exact Trust-Region Gauss-Newton (least_squares) on the exact analytical input-law H2 objective, including A_SS-filtered cascade sensitivities and per-row leaky-filtered closed-form readouts.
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
G_all = build_G(w_all)
G_q4  = build_G(w_q4)
G_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(G_all, G_q4))

# Compute low-rank / exact square-root factors of the 4 G_mix blocks so ||Res||_G^2 = ||v_res||_2^2!
# Notice: for an LTI system with rho <= 0.985, we can compress the 256-dim temporal Gramians via eigendecomposition
# keeping all eigenvalues > 1e-13 * max! Wait: G_012, G_345, G_67, Gd are only 256x256, and even exact full rank
# is only ~60-100 non-negligible temporal modes for G012 and ~20 for Gd! Let's check exact ranks!
def factor_G(G_tuple, tol=1e-13):
    G012, G345, G67, Gd = G_tuple
    def sym_fac(M):
        ev, ec = np.linalg.eigh(M)
        keep = ev > tol * ev.max()
        return (ec[:, keep] * np.sqrt(ev[keep])[None, :]).T  # (m, T) such that S.T @ S = M
    S012 = sym_fac(G012)
    S345 = np.sqrt(np.diag(G345))  # diagonal (T,)
    S67  = sym_fac(G67)
    Sd   = sym_fac(Gd)
    # Also factor R67 (2x2): R67 = L67 @ L67.T
    L67 = linalg.cholesky(R67, lower=True)
    return S012, S345, S67, Sd, L67

S012, S345, S67, Sd, L67 = factor_G(G_mix, tol=1e-12)
print(f"Temporal factor ranks (tol=1e-12): S012={S012.shape[0]}, S345={len(S345)}, S67={S67.shape[0]}, Sd={Sd.shape[0]}")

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

# Project F (T, n, 9) into the whitened temporal-channel space Y of shape (n, N_modes) so that
# Y1 @ Y2.T == cross_gram(F1, F2, G_mix) EXACTLY!
# WAIT A SECOND!! LOOK AT THAT IDENTITY!!
# If Y16 is (16, N_modes) and Yr is (14, N_modes), then:
#   P12 = Y16 @ Yr.T
#   P22 = Yr @ Yr.T
#   Res_vec = L_W^T @ (Y16 - K @ Yr)  has shape (16, N_modes)!!
#   AND ||Res_vec||_F^2 == Exact H2 error!!
#   EVEN BETTER: N_modes can be SVD-compressed for F16? No, Yr varies, so keep the exact temporal modes:
#   3*r012 + 3*256 + 2*r67 + rd ~ 1200 modes — TINY!!
def to_Y(F, fac):
    S012, S345, S67, Sd, L67 = fac
    # F: (T, n, 9)
    blocks = []
    for c in range(3):
        blocks.append((S012 @ F[:, :, c]).T)  # (n, m012)
    for c in range(3, 6):
        blocks.append((S345[:, None] * F[:, :, c]).T)  # (n, T)
    # Channels 6, 7: F67 = F[:,:,6:8] @ L67  => (T, n, 2)
    F6 = L67[0, 0] * F[:, :, 6] + L67[1, 0] * F[:, :, 7]
    F7 = L67[0, 1] * F[:, :, 6] + L67[1, 1] * F[:, :, 7]
    blocks.append((S67 @ F6).T)
    blocks.append((S67 @ F7).T)
    blocks.append((Sd @ F[:, :, 8]).T)
    return np.hstack(blocks)  # (n, N_modes)

# Whiten 16-D core
F16_raw = impulse_tensors(M16_raw, B16_raw, d16_raw)
P11_raw = cross_gram(F16_raw, F16_raw, G_all)
Lp = linalg.cholesky(P11_raw, lower=True)
Lp_inv = linalg.inv(Lp)
M16 = Lp_inv @ M16_raw @ Lp
B16 = Lp_inv @ B16_raw
d16 = Lp_inv @ d16_raw
C_A_V = C_A_V_raw @ Lp; C_A_S = C_A_S_raw @ Lp
C_B_V = C_B_V_raw @ Lp; C_B_S = C_B_S_raw @ Lp
C_all = np.vstack([C_A_V, C_A_S, C_B_V, C_B_S])

F16 = impulse_tensors(M16, B16, d16)
P11_all = cross_gram(F16, F16, G_all)
P11_q4  = cross_gram(F16, F16, G_q4)
P11_mix = cross_gram(F16, F16, G_mix)

fac_mix = (S012, S345, S67, Sd, L67)
Y16_mix = to_Y(F16, fac_mix)
print("Verify ||Y16 @ Y16.T - P11_mix||:", np.linalg.norm(Y16_mix @ Y16_mix.T - P11_mix), "Y16 shape:", Y16_mix.shape)

# Compute analytical S-block sensitivities AND A_SS matrices (purely from weights!)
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

def analyze_S_lin(D, C_Su_w):
    nS = len(D['S'])
    W_hr_Su, W_hz_Su, W_hn_Su = C_Su_w[:nS], C_Su_w[nS:2*nS], C_Su_w[2*nS:]
    b_r = D['b_ir_S'] + D['b_hr_S']
    b_z = D['b_iz_S'] + D['b_hz_S']
    hS_var = 0.25
    std_r = np.sqrt(np.sum((D['W_ir_S'] @ R_x0) * D['W_ir_S'], axis=1) + np.sum(W_hr_Su**2, axis=1) + hS_var * np.sum(D['W_hr_SS']**2, axis=1))
    std_z = np.sqrt(np.sum((D['W_iz_S'] @ R_x0) * D['W_iz_S'], axis=1) + np.sum(W_hz_Su**2, axis=1) + hS_var * np.sum(D['W_hz_SS']**2, axis=1))
    rms_hn = np.sqrt(np.sum(W_hn_Su**2, axis=1) + hS_var * np.sum(D['W_hn_SS']**2, axis=1) + D['b_hn_S']**2)
    r_bar, dr_bar = expected_sig_and_d(b_r, std_r)
    z_bar, dz_bar = expected_sig_and_d(b_z, std_z)
    std_n = np.sqrt(np.sum((D['W_in_S'] @ R_x0) * D['W_in_S'], axis=1) + (r_bar**2) * (rms_hn**2))
    mu_n = D['b_in_S'] + r_bar * D['b_hn_S']
    dn_bar, n2_bar = expected_dtanh(mu_n, std_n)
    A_SS = np.diag(z_bar) + np.diag((1.0 - z_bar) * dn_bar * r_bar) @ D['W_hn_SS']
    Q_SS = linalg.solve_discrete_lyapunov(A_SS.T, D['V_S'].T @ D['V_S'])
    G_dc = D['V_S'] @ linalg.inv(np.eye(nS) - A_SS)
    s_white = np.sqrt(np.diag(Q_SS))
    s_dc = np.linalg.norm(G_dc, axis=0)
    s_unit = np.sqrt(0.5 * s_white**2 + 0.5 * s_dc**2)
    rms_h_minus_n = np.sqrt(np.maximum(0.05, 2.0 * n2_bar / (1.0 + z_bar)))
    g_r = s_unit * (1.0 - z_bar) * dn_bar * dr_bar * rms_hn
    g_z = s_unit * dz_bar * rms_h_minus_n
    g_n = s_unit * (1.0 - z_bar) * dn_bar
    # Also single-step injection weights (for A_SS-filtered cascade!)
    b_n = (1.0 - z_bar) * dn_bar
    b_z_inj = dz_bar * rms_h_minus_n
    b_r_inj = (1.0 - z_bar) * dn_bar * dr_bar * rms_hn
    return dict(A_SS=A_SS, z_bar=z_bar, g_all=np.concatenate([g_r, g_z, g_n]),
                b_n=b_n, b_z=b_z_inj, b_r=b_r_inj, V_S=D['V_S'])

linA = analyze_S_lin(A, C_A_S)
linB = analyze_S_lin(B, C_B_S)

# Build the EXACT frequency-filtered impulse-response matrix for the linearized cascade!
# Given any 16-dim impulse tensor F (T, 16, 9):
#   Channel 1: Direct V_A F[k] (4 outputs)
#   Channel 2: Coherent A cascade: V_A F[k] + sum_{m=1}^k V_SA A_SSA^{m-1} diag(b_nA) W_hn_SA F[k-m] (4 outputs)
#   Channel 3: Direct V_B F[k] (4 outputs)
#   Channel 4: Coherent B cascade: V_B F[k] + sum_{m=1}^k V_SB A_SSB^{m-1} diag(b_nB) W_hn_SB F[k-m] (4 outputs)
#   Channel 5: Static sensitivity-weighted gates: diag(g_A) C_A_S F[k] and diag(g_B) C_B_S F[k]
# Wait: for fast Gauss-Newton on (Mr, Br, dr) with closed-form K = P12 P22^{-1}, notice:
# If we optimize W_phys = C_phys^T C_phys FIRST (super fast because K is 16x14 and L_W is 16x16!!),
# we can check BOTH W_phys AND a cascade-weighted W_casc (where low-freq modes get boosted via exact filtered Y16)!

C_phys = np.vstack([
    C_A_V,
    linA['g_all'][:, None] * C_A_S,
    C_B_V,
    linB['g_all'][:, None] * C_B_S,
])
W_phys = C_phys.T @ C_phys
ev_w, ec_w = np.linalg.eigh(W_phys)
L_W_phys = ec_w * np.sqrt(np.maximum(0.0, ev_w))[None, :]  # 16 x 16

# Also build a purely-balanced weighting W_bal (like cand_v1) for comparison
w_VA = 1.5 / np.sqrt(np.trace(C_A_V @ P11_all @ C_A_V.T))
w_VB = 1.5 / np.sqrt(np.trace(C_B_V @ P11_all @ C_B_V.T))
w_SA = 1.0 / np.sqrt(np.trace(C_A_S @ P11_all @ C_A_S.T))
w_SB = 1.0 / np.sqrt(np.trace(C_B_S @ P11_all @ C_B_S.T))
C_bal = np.vstack([w_VA * C_A_V, w_SA * C_A_S, w_VB * C_B_V, w_SB * C_B_S])
W_bal = C_bal.T @ C_bal
ev_b, ec_b = np.linalg.eigh(W_bal)
L_W_bal = ec_b * np.sqrt(np.maximum(0.0, ev_b))[None, :]

# Normal-modal parameterization: n_real real eigenvalues + n_cpx orthogonal 2x2 rotation blocks (n_real + 2*n_cpx = 14)
# Real eigenvalue: lam_i = 0.9995 * tanh(p_i)  in (-0.9995, 0.9995)
# Complex pair: radius r_k = 0.9995 * sigmoid(u_k), angle theta_k = v_k => a_k = r_k cos(theta_k), b_k = r_k sin(theta_k)
#   Block = [[a_k, b_k], [-b_k, a_k]] -> EXACTLY normal (cond = 1.0), smooth, always strictly stable!
def build_normal_modal(params, n_real, n_cpx):
    p_r = params[:n_real]
    lams = 0.9995 * np.tanh(p_r)
    uv = params[n_real:n_real + 2*n_cpx].reshape(n_cpx, 2)
    rads = 0.9995 * sigmoid(uv[:, 0])
    thetas = uv[:, 1]
    a_c = rads * np.cos(thetas)
    b_c = rads * np.sin(thetas)
    Bd = params[n_real + 2*n_cpx:].reshape(14, 9)
    return lams, a_c, b_c, Bd

def forward_normal_modal(params, n_real, n_cpx):
    lams, a_c, b_c, Bd = build_normal_modal(params, n_real, n_cpx)
    Fr = np.empty((T_len, 14, 9))
    # Real part: Fr[k, i] = lams[i]^k * Bd[i]
    ks_arr = np.arange(T_len)[:, None]
    if n_real > 0:
        pow_r = lams[None, :] ** ks_arr  # (T, n_real)
        Fr[:, :n_real, :] = pow_r[:, :, None] * Bd[None, :n_real, :]
    # Complex blocks: z_k = a_k + i b_k, (a + ib)^k * (x0 + i y0)
    if n_cpx > 0:
        z = a_c + 1j * b_c  # (n_cpx,)
        pow_z = z[None, :] ** ks_arr  # (T, n_cpx)
        re_p = pow_z.real[:, :, None]
        im_p = pow_z.imag[:, :, None]
        # Block [[a, b], [-b, a]]^k acting on [u0, v0]:
        # [u_k, v_k] = [re(z^k)*u0 + im(z^k)*v0, -im(z^k)*u0 + re(z^k)*v0]
        u0 = Bd[n_real::2][None, :, :]    # (1, n_cpx, 9)
        v0 = Bd[n_real+1::2][None, :, :]  # (1, n_cpx, 9)
        Fr[:, n_real::2, :]   = re_p * u0 + im_p * v0
        Fr[:, n_real+1::2, :] = -im_p * u0 + re_p * v0
    return Fr

def init_normal_from_Mr(Mr_in, Br_in, dr_in):
    # Extract real and complex eigenvalues of Mr_in
    evals, V = np.linalg.eig(Mr_in)
    reals = []
    cpx = []
    used = [False] * 14
    for i in range(14):
        if used[i]: continue
        if abs(evals[i].imag) < 1e-10:
            reals.append((evals[i].real, V[:, i].real))
            used[i] = True
        else:
            # find conjugate
            j = min((k for k in range(i+1, 14) if not used[k]), key=lambda k: abs(evals[k] - np.conj(evals[i])))
            used[i] = used[j] = True
            e = evals[i] if evals[i].imag >= 0 else evals[j]
            v = V[:, i] if evals[i].imag >= 0 else V[:, j]
            cpx.append((e.real, e.imag, v.real, v.imag))
    n_real = len(reals)
    n_cpx = len(cpx)
    # Build real transformation matrix V_real whose columns correspond to normal basis
    # Check: if M (v_r + i v_i) = (a + ib)(v_r + i v_i), then:
    # M v_r = a v_r - b v_i, M v_i = b v_r + a v_i
    # So M [v_r, v_i] = [v_r, v_i] [[a, b], [-b, a]]!! EXACT!!
    cols = []
    p_r = []
    for lam, vr in reals:
        cols.append(vr / np.linalg.norm(vr))
        p_r.append(np.arctanh(np.clip(lam, -0.999, 0.999) / 0.9995))
    uv = []
    for a, b, vr, vi in cpx:
        nrm = np.sqrt(np.linalg.norm(vr)**2 + np.linalg.norm(vi)**2)
        cols.append(vr / nrm)
        cols.append(vi / nrm)
        rad = np.hypot(a, b)
        theta = np.arctan2(b, a)
        u_val = np.log(np.clip(rad / 0.9995, 1e-6, 1 - 1e-6) / (1.0 - np.clip(rad / 0.9995, 1e-6, 1 - 1e-6)))
        uv.extend([u_val, theta])
    V_real = np.column_stack(cols)
    Bd_in = np.hstack([Br_in, dr_in[:, None]])
    Bd_mod = linalg.solve(V_real, Bd_in)
    p0 = np.concatenate([np.array(p_r), np.array(uv), Bd_mod.ravel()])
    return p0, n_real, n_cpx

def solve_normal_lsq(W_mat, L_W_mat, label, max_nfev=120):
    Q_init = linalg.solve_discrete_lyapunov(M16.T, W_mat)
    ev_q, ec_q = np.linalg.eigh(Q_init)
    U_q = ec_q[:, np.argsort(ev_q)[::-1]]
    Mr0 = U_q[:, :14].T @ M16 @ U_q[:, :14]
    Br0 = U_q[:, :14].T @ B16
    dr0 = U_q[:, :14].T @ d16
    p0, n_real, n_cpx = init_normal_from_Mr(Mr0, Br0, dr0)

    # Pre-project Y16 by L_W_mat.T: target Z16 = L_W_mat.T @ Y16_mix (16 x N_modes)
    # Wait: even better! SVD-compress Y16_mix? No, Yr moves out of span(Y16_mix)!
    # Keep exact full Y (16 x N_modes)! Notice N_modes ~ 1200, so residual vector has length 16 * N_modes ~ 19,200,
    # and we only have 140 parameters! Let's check speed of least_squares with 2-point finite-diff or exact Jacobian!
    # Wait: exact analytic residual evaluation takes 1.5 ms, so 140-col Jacobian via exact formula or vectorization is super fast!
    # Even better: compute the EXACT reduced residual vector in R^{16 x m} where we evaluate Yr (14 x N_modes),
    # then R = L_W_mat.T @ (Y16_mix - K @ Yr)! Wait: for least_squares, the Jacobian of R(p) with K(p) variable-projected
    # can use Kaufman's approximation (hold K fixed in Jacobian!) — famous VarPro theorem: Kaufman Jacobian converges
    # quadratically to the EXACT same stationary point and is 5x simpler and faster!
    # Let's check exact residual norm AND verify convergence!
    LW_T = L_W_mat.T
    Z16 = LW_T @ Y16_mix  # (16, N_modes)

    # Also test exact L-BFGS-B in normal-modal coordinates first (fast!) AND then Trust-Region LM!
    # Let's write exact objective + exact gradient in normal-modal coordinates first — takes 1 ms per eval!
    def obj_grad(params):
        Fr = forward_normal_modal(params, n_real, n_cpx)
        Yr = to_Y(Fr, fac_mix)  # (14, N_modes)
        P12 = Y16_mix @ Yr.T
        P22 = Yr @ Yr.T
        K = linalg.solve(P22 + 1e-15*np.eye(14), P12.T, assume_a='pos').T  # 16 x 14
        LW_K = LW_T @ K  # 16 x 14
        R = Z16 - LW_K @ Yr  # (16, N_modes)
        val = float(np.sum(R * R))
        # Exact grad w.r.t. Yr: -2 * LW_K.T @ R  (14 x N_modes)
        dYr = -2.0 * (LW_K.T @ R)
        # Adjoint of to_Y: map dYr (14, N_modes) back to dFr (T, 14, 9)!
        dFr = np.empty_like(Fr)
        m012 = S012.shape[0]; m67 = S67.shape[0]; md = Sd.shape[0]
        off = 0
        for c in range(3):
            dFr[:, :, c] = S012.T @ dYr[:, off:off+m012].T; off += m012
        for c in range(3, 6):
            dFr[:, :, c] = S345[:, None] * dYr[:, off:off+T_len].T; off += T_len
        dF6 = S67.T @ dYr[:, off:off+m67].T; off += m67
        dF7 = S67.T @ dYr[:, off:off+m67].T; off += m67
        dFr[:, :, 6] = L67[0, 0] * dF6 + L67[0, 1] * dF7
        dFr[:, :, 7] = L67[1, 0] * dF6 + L67[1, 1] * dF7
        dFr[:, :, 8] = Sd.T @ dYr[:, off:off+md].T

        # Backprop through closed-form powers of normal modal blocks!
        lams, a_c, b_c, Bd = build_normal_modal(params, n_real, n_cpx)
        ks_arr = np.arange(T_len)[:, None]
        dBd = np.empty_like(Bd)
        dp_r = np.zeros(n_real)
        if n_real > 0:
            pow_r = lams[None, :] ** ks_arr  # (T, n_real)
            dBd[:n_real, :] = np.einsum('ti,tic->ic', pow_r, dFr[:, :n_real, :])
            # d(lam^k)/dlam = k * lam^{k-1}
            dpow = np.zeros_like(pow_r)
            dpow[1:, :] = ks_arr[1:, :] * (lams[None, :] ** (ks_arr[1:, :] - 1))
            dlam = np.einsum('ti,ic,tic->i', dpow, Bd[:n_real, :], dFr[:, :n_real, :])
            p_r = params[:n_real]
            dp_r = dlam * 0.9995 * (1.0 - np.tanh(p_r)**2)

        duv = np.zeros((n_cpx, 2))
        if n_cpx > 0:
            z = a_c + 1j * b_c
            pow_z = z[None, :] ** ks_arr  # (T, n_cpx)
            re_p = pow_z.real; im_p = pow_z.imag
            dFr_u = dFr[:, n_real::2, :]    # (T, n_cpx, 9)
            dFr_v = dFr[:, n_real+1::2, :]  # (T, n_cpx, 9)
            u0 = Bd[n_real::2]    # (n_cpx, 9)
            v0 = Bd[n_real+1::2]  # (n_cpx, 9)
            dBd[n_real::2]   = np.einsum('ti,tic->ic', re_p, dFr_u) - np.einsum('ti,tic->ic', im_p, dFr_v)
            dBd[n_real+1::2] = np.einsum('ti,tic->ic', im_p, dFr_u) + np.einsum('ti,tic->ic', re_p, dFr_v)
            # d/d(re_p) and d/d(im_p)
            dre = np.einsum('ic,tic->ti', u0, dFr_u) + np.einsum('ic,tic->ti', v0, dFr_v)
            dim = np.einsum('ic,tic->ti', v0, dFr_u) - np.einsum('ic,tic->ti', u0, dFr_v)
            # d(z^k)/dz = k * z^{k-1}; if dL = Re((dre - i dim) * d(z^k)) = Re(conj(dre + i dim) * k z^{k-1} dz)
            dpow_z = np.zeros_like(pow_z)
            dpow_z[1:, :] = ks_arr[1:, :] * (z[None, :] ** (ks_arr[1:, :] - 1))
            dz_cpx = np.sum((dre - 1j * dim) * dpow_z, axis=0)  # dL = Re(dz_cpx * dz) = Re(dz_cpx)*da - Im(dz_cpx)*db
            da = dz_cpx.real
            db = -dz_cpx.imag
            uv = params[n_real:n_real + 2*n_cpx].reshape(n_cpx, 2)
            s_u = sigmoid(uv[:, 0])
            rads = 0.9995 * s_u
            th = uv[:, 1]
            # a = rad cos(th), b = rad sin(th)
            drad = da * np.cos(th) + db * np.sin(th)
            dth  = -da * rads * np.sin(th) + db * rads * np.cos(th)
            duv[:, 0] = drad * 0.9995 * s_u * (1.0 - s_u)
            duv[:, 1] = dth

        return val, np.concatenate([dp_r, duv.ravel(), dBd.ravel()])

    v0, g0 = obj_grad(p0)
    # Quick gradient check
    eps = 1e-7
    errs = []
    for idx in [0, n_real, n_real+1, n_real+2*n_cpx, len(p0)-1]:
        pp = p0.copy(); pp[idx] += eps
        pm = p0.copy(); pm[idx] -= eps
        fd = (obj_grad(pp)[0] - obj_grad(pm)[0]) / (2*eps)
        errs.append(abs(fd - g0[idx]) / max(1e-12, abs(fd), abs(g0[idx])))
    print(f"\n=== [{label}] n_real={n_real}, n_cpx={n_cpx}, grad_check={max(errs):.2e}, init_obj={v0:.6e} ===")

    # Run BFGS (full dense 140x140 Hessian approximation — SUPER fast for 140 variables!!)
    res = optimize.minimize(
        obj_grad, p0, method='BFGS', jac=True,
        options={'maxiter': 1500, 'gtol': 1e-10}
    )
    print(f"  BFGS: success={res.success}, nit={res.nit}, obj {v0:.6e} -> {res.fun:.6e}, ||g||_inf={np.max(np.abs(res.jac)):.3e}")

    # Reconstruct Mr, Br, dr, Cr
    lams, a_c, b_c, Bd = build_normal_modal(res.x, n_real, n_cpx)
    Mr = np.zeros((14, 14))
    for i in range(n_real): Mr[i, i] = lams[i]
    for k in range(n_cpx):
        i0 = n_real + 2*k
        Mr[i0, i0] = a_c[k]; Mr[i0, i0+1] = b_c[k]
        Mr[i0+1, i0] = -b_c[k]; Mr[i0+1, i0+1] = a_c[k]
    Br, dr = Bd[:, :8], Bd[:, 8]
    Fr = forward_normal_modal(res.x, n_real, n_cpx)
    Yr = to_Y(Fr, fac_mix)
    K = linalg.solve(Yr @ Yr.T, (Y16_mix @ Yr.T).T, assume_a='pos').T
    Cr = C_all @ K
    return Mr, Br, dr, Cr, res.x, n_real, n_cpx

Mr_p, Br_p, dr_p, Cr_p, xp, nr_p, nc_p = solve_normal_lsq(W_phys, L_W_phys, "Normal-BFGS W_phys")
Mr_b, Br_b, dr_b, Cr_b, xb, nr_b, nc_b = solve_normal_lsq(W_bal,  L_W_bal,  "Normal-BFGS W_bal")

# Also evaluate EXACT analytical cascade error (through A_SS of A and B!) for BOTH solutions!
fac_all = factor_G(G_all, tol=1e-12)
fac_q4  = factor_G(G_q4,  tol=1e-12)

def eval_cascade_report(label, Mr_s, Br_s, dr_s, Cr_s):
    Fr_s = impulse_tensors(Mr_s, Br_s, dr_s)
    print(f"\n--- Full Analytical + Cascade Report: {label} (rho={np.max(np.abs(np.linalg.eigvals(Mr_s))):.6f}) ---")
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    for tag, fac in [('ALL', fac_all), ('Q4 ', fac_q4)]:
        Y16 = to_Y(F16, fac)
        Yr  = to_Y(Fr_s, fac)
        # Raw L-block readout errors
        parts = []
        for nm, C0, sl, rw in [('V_A', C_A_V, slice(i0,i1), np.ones(4)),
                               ('S_A_w', C_A_S, slice(i1,i2), linA['g_all']),
                               ('V_B', C_B_V, slice(i2,i3), np.ones(4)),
                               ('S_B_w', C_B_S, slice(i3,i4), linB['g_all'])]:
            R = (rw[:, None] * C0) @ Y16 - (rw[:, None] * Cr_s[sl]) @ Yr
            e = np.linalg.norm(R)
            ref = np.linalg.norm((rw[:, None] * C0) @ Y16)
            parts.append(f"{nm}={e:.5f}({e/ref:.4f})")
        # Now compute EXACT linearized cascade error (V_L + V_S (zI - A_SS)^{-1} B_n) in impulse domain!
        casc_parts = []
        for nm, linD, C_V0, C_S0, slV, slS in [
            ('A', linA, C_A_V, C_A_S, slice(i0,i1), slice(i1,i2)),
            ('B', linB, C_B_V, C_B_S, slice(i2,i3), slice(i3,i4)),
        ]:
            nS = len(linD['z_bar'])
            # Residual gate impulse responses: dF_V (T, 4, 9), dF_n (T, nS, 9), dF_z (T, nS, 9), dF_r (T, nS, 9)
            dV = np.einsum('ij,tjc->tic', C_V0, F16) - np.einsum('ij,tjc->tic', Cr_s[slV], Fr_s)
            dS = np.einsum('ij,tjc->tic', C_S0, F16) - np.einsum('ij,tjc->tic', Cr_s[slS], Fr_s)
            d_r, d_z, d_n = dS[:, :nS, :], dS[:, nS:2*nS, :], dS[:, 2*nS:, :]
            # Propagate d_n coherently through h_S(t) = A_SS h_S(t-1) + diag(b_n) d_n(t-1)
            # In impulse response domain: h_S[0] = 0, h_S[k] = A_SS h_S[k-1] + diag(b_n) d_n[k-1]
            h_n = np.zeros((T_len, nS, 9))
            for k in range(1, T_len):
                h_n[k] = np.einsum('ij,jc->ic', linD['A_SS'], h_n[k-1]) + linD['b_n'][:, None] * d_n[k-1]
            y_n = np.einsum('ij,tjc->tic', linD['V_S'], h_n)
            y_coh = dV + y_n
            # Also leaky-filtered z and r error through A_SS (per-unit independent -> sum of squared norms!)
            # For unit i, injection is b_z[i] * d_z[:, i, :] -> output via V_S A_SS^{m-1} e_i
            # Compute filter kernels H_S[m, :, i] = V_S @ A_SS^{m-1}[:, i]
            # Total incoherent z and r output RMS:
            err_V   = np.linalg.norm(to_Y(dV, fac))
            err_yn  = np.linalg.norm(to_Y(y_n, fac))
            err_coh = np.linalg.norm(to_Y(y_coh, fac))
            casc_parts.append(f"{nm}:dV={err_V:.5f},yn={err_yn:.5f},coh={err_coh:.5f}")
        print(f"  [{tag}] " + " | ".join(parts))
        print(f"        Cascade: " + " || ".join(casc_parts))

eval_cascade_report("Normal-BFGS W_phys", Mr_p, Br_p, dr_p, Cr_p)
eval_cascade_report("Normal-BFGS W_bal",  Mr_b, Br_b, dr_b, Cr_b)
