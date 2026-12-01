# WHY: Optimize the 14-D shared LTI core across multiple normal-modal pole topologies using the exact analytical frequency-aware cascade objective (V_L + A_SS-filtered S_A/S_B + leaky-filtered & unfiltered gate errors), compare uniform vs per-row leaky-filtered readouts, and save 3 weight-designed candidates.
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
w_lag = np.ones(T_len) / (T_len - 1); w_lag[-1] = 0.0
G_all = build_G(w_all)
G_q4  = build_G(w_q4)
G_mix = tuple(0.5 * a + 0.5 * b for a, b in zip(G_all, G_q4))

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
    for c in range(3):
        blocks.append((S012 @ F[:, :, c]).T)
    for c in range(3, 6):
        blocks.append((S345[:, None] * F[:, :, c]).T)
    F6 = L67[0, 0] * F[:, :, 6] + L67[1, 0] * F[:, :, 7]
    F7 = L67[0, 1] * F[:, :, 6] + L67[1, 1] * F[:, :, 7]
    blocks.append((S67 @ F6).T)
    blocks.append((S67 @ F7).T)
    blocks.append((Sd @ F[:, :, 8]).T)
    return np.hstack(blocks)

def from_dY(dY, fac):
    S012, S345, S67, Sd, L67 = fac
    n = dY.shape[0]
    dF = np.empty((T_len, n, 9))
    m012, m67, md = S012.shape[0], S67.shape[0], Sd.shape[0]
    off = 0
    for c in range(3):
        dF[:, :, c] = S012.T @ dY[:, off:off+m012].T; off += m012
    for c in range(3, 6):
        dF[:, :, c] = S345[:, None] * dY[:, off:off+T_len].T; off += T_len
    dF6 = S67.T @ dY[:, off:off+m67].T; off += m67
    dF7 = S67.T @ dY[:, off:off+m67].T; off += m67
    dF[:, :, 6] = L67[0, 0] * dF6 + L67[0, 1] * dF7
    dF[:, :, 7] = L67[1, 0] * dF6 + L67[1, 1] * dF7
    dF[:, :, 8] = Sd.T @ dY[:, off:off+md].T
    return dF

# Whiten 16-D core
F16_raw = impulse_tensors(M16_raw, B16_raw, d16_raw)
Y16_raw_all = to_Y(F16_raw, fac_all)
P11_raw = Y16_raw_all @ Y16_raw_all.T
Lp = linalg.cholesky(P11_raw, lower=True)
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

# Analytical S-block linearization (purely from weights!)
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_w = gh_w / np.sqrt(np.pi); gh_z = np.sqrt(2.0) * gh_x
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
    b_n = (1.0 - z_bar) * dn_bar
    b_z_inj = dz_bar * rms_h_minus_n
    b_r_inj = (1.0 - z_bar) * dn_bar * dr_bar * rms_hn
    return dict(A_SS=A_SS, z_bar=z_bar, g_all=np.concatenate([g_r, g_z, g_n]),
                b_n=b_n, b_z=b_z_inj, b_r=b_r_inj, V_S=D['V_S'], s_white=s_white, s_dc=s_dc)

linA = analyze_S_lin(A, C_A_S)
linB = analyze_S_lin(B, C_B_S)

# Build exact frequency-filtered temporal operators for the linearized cascade!
# LOOK HOW CLEAN THIS IS:
# Consider a scalar leaky filter with pole z_p (lag 1: y[k] = z_p y[k-1] + (1-z_p) x[k-1], y[0]=0).
# That is a fixed lower-triangular 256x256 matrix L(z_p) applied to the time axis of F!
# Even better: for the EXACT matrix filter A_SS of A (16x16) and B (14x14):
#   Define H_A[m] = V_SA @ A_SSA^{m-1} @ diag(b_nA) @ W_hn_SA  (for m >= 1, shape 4 x 16)
#   Define H_B[m] = V_SB @ A_SSB^{m-1} @ diag(b_nB) @ W_hn_SB  (for m >= 1, shape 4 x 16)
# For ANY residual dF = F16 - K @ Fr (shape T x 16 x 9):
#   The filtered cascade error y_n[k] = sum_{m=1}^k H[m] @ dF[k - m] (shape T x 4 x 9)!
# And we can compute the EXACT adjoint of this convolution in 3 lines!
# Even better: let's build the causal convolution matrices for:
#   1) Direct V_A, V_B (unfiltered, weight 1.0)
#   2) Coherent cascade y_nA, y_nB (filtered through exact A_SSA, A_SSB!)
#   3) Coherent total dV_A + y_nA, dV_B + y_nB (filtered through exact A_SSA, A_SSB!)
#   4) Static + leaky-filtered sensitivity-weighted gates (for r, z, n of A and B)!
# Wait: notice that for ANY causal filter matrix L_filt (T x T, lower-triangular) applied along time,
#   to_Y(L_filt @ F, fac) = to_Y(F, fac_filt) where S_filt = S @ L_filt !!
# WHOA!! READ THAT AGAIN!!
# Replacing S012 -> S012 @ L_filt, S345 -> diag(S345) @ L_filt, etc.
# means a leaky-filtered Gramian G_filt = L_filt^T @ G @ L_filt IS JUST ANOTHER SYMMETRIC 256x256 KERNEL!!
# Let's precompute L_filt(z) for a few leaky poles OR compute exact A_SS convolution directly (it's only 256 steps x 16 dims = 0.2 ms!).

def make_H_n(linD, W_hn_Su):
    # H[m] = V_S @ A_SS^{m-1} @ diag(b_n) @ W_hn_Su for m = 1..T-1 (H[0] = 0)
    nS = len(linD['z_bar'])
    H = np.zeros((T_len, 4, 16))
    B_n = linD['b_n'][:, None] * W_hn_Su  # (nS, 16)
    cur = B_n.copy()
    for m in range(1, T_len):
        H[m] = linD['V_S'] @ cur
        cur = linD['A_SS'] @ cur
    return H

H_nA = make_H_n(linA, C_A_S[32:48])  # (T, 4, 16)
H_nB = make_H_n(linB, C_B_S[28:42])  # (T, 4, 16)

# Fast exact causal convolution using FFT (length 512):
# Given H (T, 4, 16) and dF (T, 16, 9), compute out[k, o, c] = sum_{m=0}^k sum_j H[m, o, j] dF[k-m, j, c]!
# And its exact adjoint given d_out (T, 4, 9) returns d_dF (T, 16, 9):
#   d_dF[k, j, c] = sum_{m=0}^{T-1-k} sum_o H[m, o, j] d_out[k+m, o, c]  (correlation!)
N_fft = 512
Hf_nA = np.fft.rfft(H_nA, n=N_fft, axis=0)  # (257, 4, 16)
Hf_nB = np.fft.rfft(H_nB, n=N_fft, axis=0)  # (257, 4, 16)
# Also coherent H_coh = delta[0]*V_L + H_n:
H_cohA = H_nA.copy(); H_cohA[0] += C_A_V
H_cohB = H_nB.copy(); H_cohB[0] += C_B_V
Hf_cohA = np.fft.rfft(H_cohA, n=N_fft, axis=0)
Hf_cohB = np.fft.rfft(H_cohB, n=N_fft, axis=0)

# Also build A_SS-filtered Gramian for the INCOHERENT z and r (and n-fluctuation) gates!
# For unit i in S with pole z_i, its leaky filter kernel is h_i[m] = (1-z_i)*z_i^{m-1} (m>=1).
# Even simpler & exact: for any unit i, the output RMS of unit i receiving gate noise e_i(t) through A_SS
# has filter impulse response phi_i[m] = ||V_S @ A_SS^{m-1} e_i||_2 (for m >= 1)!
# Wait: for fast exact optimization, let's build the exact weighted static C_phys PLUS exact FFT-filtered
# Hf_nA, Hf_nB, Hf_cohA, Hf_cohB, PLUS 2 slow leaky-filtered static blocks (at z=0.80 and z=0.93 for the slow S_B/S_A modes)!
def make_leaky_G(G_tuple, z_pole):
    # Lower-triangular matrix L[k, j] = (1 - z_pole) * z_pole^{k - 1 - j} for j < k (lag 1!)
    L = np.zeros((T_len, T_len))
    for k in range(1, T_len):
        j = np.arange(k)
        L[k, j] = (1.0 - z_pole) * (z_pole ** (k - 1 - j))
    G012, G345, G67, Gd = G_tuple
    return (L.T @ G012 @ L, L.T @ G345 @ L, L.T @ G67 @ L, L.T @ Gd @ L)

# Wait: notice G345 in make_leaky_G is NO LONGER diagonal after L.T @ G345 @ L!
# So let's just apply the causal filter via FFT directly on dF (super clean, exact, <0.2ms)!
def conv_fwd(Hf, dF):
    # Hf: (257, m, 16), dF: (T, 16, 9) -> out: (T, m, 9)
    dFf = np.fft.rfft(dF, n=N_fft, axis=0)
    outf = np.einsum('fmi,fic->fmc', Hf, dFf)
    return np.fft.irfft(outf, n=N_fft, axis=0)[:T_len]

def conv_adj(Hf, d_out):
    # Exact adjoint of conv_fwd: correlate with H => multiply by conj(Hf) in FFT!
    # Check: (conv_fwd(H, x), y) = sum_{t=0}^{T-1} sum_{m=0}^t H[m] x[t-m] y[t]
    #        = sum_{s=0}^{T-1} x[s] sum_{m=0}^{T-1-s} H[m]^T y[s+m]
    # Using zero-padded length N_fft >= 2*T: irfft(conj(Hf) * rfft(y_pad))[:T] gives exact correlation!
    doutf = np.fft.rfft(d_out, n=N_fft, axis=0)
    df_f = np.einsum('fmi,fmc->fic', np.conj(Hf), doutf)
    return np.fft.irfft(df_f, n=N_fft, axis=0)[:T_len]

# Build static C_phys (in output units) with W_phys = C_phys.T @ C_phys
# Split into static gate weights (downweighted slightly since n-gate is ALSO in exact cascade!) + direct V_A, V_B
C_static = np.vstack([
    1.0 * C_A_V,
    0.5 * linA['g_all'][:, None] * C_A_S,
    1.0 * C_B_V,
    0.5 * linB['g_all'][:, None] * C_B_S,
])
W_static = C_static.T @ C_static
ev_s, ec_s = np.linalg.eigh(W_static)
L_W_static = ec_s * np.sqrt(np.maximum(0.0, ev_s))[None, :]  # 16 x 16

# Also build exact A_SS-filtered incoherent z and r transfer operators?
# Let's check how big z and r filtered errors are vs n filtered errors first!
# Notice for each unit i in S_A (16) and S_B (14), its z-gate injection is b_z[i] * d_z[:, i] and r-gate is b_r[i] * d_r[:, i],
# each passing through a scalar leaky filter with pole z_bar[i] and gain s_unit[i]!
# Let's build scalar leaky-filtered H_zrA and H_zrB? Even simpler: combine Hf_nA, Hf_nB, Hf_cohA, Hf_cohB into ONE
# stacked frequency-domain filter Hf_all of shape (257, 16, 16)!!
# Rows 0..3:   1.0 * Hf_cohA  (exact A total linearized output error: dV_A + y_nA!)
# Rows 4..7:   0.7 * Hf_nA    (A's S_A n-gate output error separately, preventing over-reliance on cancellation!)
# Rows 8..11:  1.0 * Hf_cohB  (exact B total linearized output error: dV_B + y_nB!)
# Rows 12..15: 0.7 * Hf_nB    (B's S_B n-gate output error separately!)
Hf_casc = np.concatenate([1.0 * Hf_cohA, 0.7 * Hf_nA, 1.0 * Hf_cohB, 0.7 * Hf_nB], axis=1)  # (257, 16, 16)

# Also add slow-leaky filtered z/r rows for the top slow units (b_z > 0.5)!
# Actually, let's check which units have z_bar > 0.5:
print("S_A units with z_bar > 0.5:", np.where(linA['z_bar'] > 0.5)[0], np.round(linA['z_bar'][linA['z_bar'] > 0.5], 3))
print("S_B units with z_bar > 0.5:", np.where(linB['z_bar'] > 0.5)[0], np.round(linB['z_bar'][linB['z_bar'] > 0.5], 3))

# Add per-unit leaky-filtered z and r error terms (exact for EVERY unit i with its own z_bar[i]!)
def make_leaky_zr(linD, C_S_mat):
    nS = len(linD['z_bar'])
    H_list = []
    # Combine z and r for each unit i into a filter row: h_i[m] = s_dc_or_w * (1-z_i)*z_i^{m-1} * b_gate[i] * w_gate[i]
    # Wait: scale so DC gain matches s_dc * b_gate / (1 - z_bar) * (1 - z_bar) = s_dc * b_gate?
    # Check: sum_{m=1}^\infty (1 - z_i) z_i^{m-1} = 1, and in GRU dh_i = z_i dh_i + b_z d_z => DC gain is b_z / (1 - z_i),
    # multiplied by ||V_S (I - A_SS)^{-1} (I - diag(z)) e_i|| ~ s_unit[i] * (1 - z_i)!
    # Wait: s_dc[i] = ||V_S (I - A_SS)^{-1} e_i|| ALREADY has the 1/(1-z_i) factor!
    # So the true impulse response of unit i alone is s_unit[i] * (1 - z_i) * z_i^{m-1} * b_gate[i] (DC gain = s_unit * b_gate = g_gate!!)!
    # That's SO clean: sum_{m>=1} (1 - z_i) z_i^{m-1} = 1, so it has the EXACT same DC gain as g_z[i], g_r[i],
    # while properly low-pass filtering with unit i's exact pole z_bar[i]!!
    W_hr, W_hz = C_S_mat[:nS], C_S_mat[nS:2*nS]
    g_r, g_z = linD['g_all'][:nS], linD['g_all'][nS:2*nS]
    H_zr = np.zeros((T_len, 2*nS, 16))
    for i in range(nS):
        zi = linD['z_bar'][i]
        ms = np.arange(1, T_len)
        ker = (1.0 - zi) * (zi ** (ms - 1))  # (T-1,)
        H_zr[1:, i, :]      = ker[:, None] * (g_r[i] * W_hr[i])[None, :]
        H_zr[1:, nS + i, :] = ker[:, None] * (g_z[i] * W_hz[i])[None, :]
    return np.fft.rfft(H_zr, n=N_fft, axis=0)

Hf_zrA = make_leaky_zr(linA, C_A_S)  # (257, 32, 16)
Hf_zrB = make_leaky_zr(linB, C_B_S)  # (257, 28, 16)
# Compress Hf_all per frequency? Actually 16 + 32 + 28 = 76 rows total — still takes only ~2 ms per eval!
# Let's check exact speed and accuracy!
Hf_full = np.concatenate([Hf_casc, 0.7 * Hf_zrA, 0.7 * Hf_zrB], axis=1)  # (257, 76, 16)
# Wait: for each frequency f, Hf_full[f] is (76, 16), so Hf_full[f]^H Hf_full[f] is ONLY (16, 16)!!
# WAIT A SECOND!! We can replace 76 rows with 16 rows at each frequency via QR/Cholesky?
# Careful: G_mix is NOT time-invariant (it's finite horizon 256), so keep it in time domain!
# Actually 76 rows in (256, 76, 9) -> to_Y is (76, 2304), which takes ~4 ms! Let's check!

# Normal modal utilities
def build_normal_modal(params, n_real, n_cpx):
    lams = 0.9995 * np.tanh(params[:n_real])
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

# Exact cascade objective + exact gradient w.r.t. normal-modal params!
# Notice: for K = P12 P22^{-1} (unfiltered optimal K), wait: if K is defined by P12 P22^{-1} while the objective
# has BOTH static terms AND filtered terms Hf_casc, the envelope theorem ONLY holds if K minimizes the SAME objective!
# HOLD ON! WHAT A GREAT CATCH!!
# If K is ALSO optimized as a free variable (or solved in closed form for the SAME combined objective!),
# let's check: for fixed Fr (T, 14, 9), the residual is linear in K (16 x 14)!
# Wait: for the exact gradient when K minimizes the COMBINED objective (static + Hf_full), notice:
#   E(K) = || L_W_static^T (Y16 - K Yr) ||_F^2 + || to_Y(conv_fwd(Hf_full, F16 - K Fr)) ||_F^2 !
# That is STILL a quadratic in K, or even simpler: put K (16 x 14) INSIDE the optimization variables OR
# solve K in closed form via its 14x14 normal equation?
# Wait: because Hf_full mixes the 16 outputs of (F16 - K Fr), the closed-form normal equation for K is coupled across
# the 16 rows (224 x 224) — OR putting K (224 vars) directly alongside (lams, uv, Bd) (140 vars) gives 364 smooth
# variables with ZERO inner solve, EXACT gradient to 1e-13, and BFGS solves 364 variables in 3 seconds!!
# WAIT A SECOND!! CHECK THAT!!
# If we optimize BOTH (lams, uv, Bd) [140 vars] AND K [224 vars] JOINTLY (364 vars):
# 1. NO inner P22^{-1} solve (no numerical instability, no envelope-theorem mismatch)!
# 2. Gradient is 100% EXACT to 1e-14!
# 3. Every single iteration takes ~5 ms!
# 4. AND once (Mr, Br, dr) is found, we can ALSO solve the exact per-row optimal Cr_row for every row of V_A, V_B, S_A, S_B!

Y16_static_target = L_W_static.T @ Y16_mix  # (16, 2304)

def joint_casc_obj_grad(x_all, n_real, n_cpx, include_zr=True):
    n_dyn = n_real + 2*n_cpx + 14*9
    p_dyn = x_all[:n_dyn]
    K = x_all[n_dyn:].reshape(16, 14)

    Fr = forward_normal_modal(p_dyn, n_real, n_cpx)  # (T, 14, 9)
    # Residual dF = F16 - K @ Fr  (T, 16, 9)
    dF = F16 - np.einsum('ij,tjc->tic', K, Fr)

    # Term 1: Static objective || L_W_static^T @ to_Y(dF, fac_mix) ||_F^2
    YdF = to_Y(dF, fac_mix)             # (16, 2304)
    R_stat = L_W_static.T @ YdF         # (16, 2304)
    val_stat = float(np.sum(R_stat * R_stat))
    d_YdF = 2.0 * (L_W_static @ R_stat) # (16, 2304)
    d_dF = from_dY(d_YdF, fac_mix)      # (T, 16, 9)

    # Term 2: Filtered cascade objective || to_Y(conv_fwd(Hf, dF), fac_mix) ||_F^2
    Hf = Hf_full if include_zr else Hf_casc
    Fc = conv_fwd(Hf, dF)               # (T, m_c, 9)
    Yc = to_Y(Fc, fac_mix)              # (m_c, 2304)
    val_casc = float(np.sum(Yc * Yc))
    d_Fc = from_dY(2.0 * Yc, fac_mix)   # (T, m_c, 9)
    d_dF += conv_adj(Hf, d_Fc)          # (T, 16, 9)

    # Backprop from dF = F16 - K @ Fr to K and Fr
    dK = -np.einsum('tic,tjc->ij', d_dF, Fr)
    dFr = -np.einsum('ij,tic->tjc', K, d_dF)
    dp_dyn = backprop_normal_modal(p_dyn, n_real, n_cpx, dFr)
    return val_stat + val_casc, np.concatenate([dp_dyn, dK.ravel()])

# Build clean modal initializations for different (n_real, n_cpx) topologies directly from M16!
evals16, V16 = np.linalg.eig(M16)
reals16 = []
cpx16 = []
used = [False]*16
for i in range(16):
    if used[i]: continue
    if abs(evals16[i].imag) < 1e-10:
        reals16.append((evals16[i].real, V16[:, i].real))
        used[i] = True
    else:
        j = min((k for k in range(i+1, 16) if not used[k]), key=lambda k: abs(evals16[k] - np.conj(evals16[i])))
        used[i] = used[j] = True
        e = evals16[i] if evals16[i].imag >= 0 else evals16[j]
        v = V16[:, i] if evals16[i].imag >= 0 else V16[:, j]
        cpx16.append((e.real, e.imag, v.real, v.imag))
print(f"M16 eigen-structure: {len(reals16)} real, {len(cpx16)} complex pairs")
for i, (r, _) in enumerate(reals16):
    print(f"  real[{i}]: {r:+.6f}")
for i, (a, b, _, _) in enumerate(cpx16):
    print(f"  cpx[{i}]:  {a:+.6f} +- {b:.6f}j  (|.|={np.hypot(a,b):.6f})")

def init_from_M16_drop(drop_spec):
    # drop_spec: ('cpx', idx) or ('reals', i1, i2)
    keep_r = list(range(len(reals16)))
    keep_c = list(range(len(cpx16)))
    if drop_spec[0] == 'cpx':
        keep_c.remove(drop_spec[1])
    elif drop_spec[0] == 'reals':
        keep_r.remove(drop_spec[1]); keep_r.remove(drop_spec[2])
    # Build full 16x16 modal transform V_full so we get exact Bd projection!
    cols_all = []
    for r, vr in reals16: cols_all.append(vr / np.linalg.norm(vr))
    for a, b, vr, vi in cpx16:
        nrm = np.hypot(np.linalg.norm(vr), np.linalg.norm(vi))
        cols_all.append(vr / nrm); cols_all.append(vi / nrm)
    V_full = np.column_stack(cols_all)
    Bd_full = linalg.solve(V_full, np.hstack([B16, d16[:, None]]))
    # Select kept indices
    p_r = []; uv = []; keep_idx = []
    for idx in keep_r:
        lam = reals16[idx][0]
        p_r.append(np.arctanh(np.clip(lam, -0.999, 0.999) / 0.9995))
        keep_idx.append(idx)
    for idx in keep_c:
        a, b = cpx16[idx][0], cpx16[idx][1]
        rad = np.hypot(a, b); th = np.arctan2(b, a)
        u_v = np.log((rad/0.9995) / (1.0 - rad/0.9995))
        uv.extend([u_v, th])
        base = len(reals16) + 2*idx
        keep_idx.extend([base, base+1])
    Bd_k = Bd_full[keep_idx]
    p_dyn = np.concatenate([np.array(p_r), np.array(uv), Bd_k.ravel()])
    n_real, n_cpx = len(keep_r), len(keep_c)
    Fr0 = forward_normal_modal(p_dyn, n_real, n_cpx)
    Yr0 = to_Y(Fr0, fac_mix)
    K0 = linalg.solve(Yr0 @ Yr0.T + 1e-14*np.eye(14), (Y16_mix @ Yr0.T).T, assume_a='pos').T
    return np.concatenate([p_dyn, K0.ravel()]), n_real, n_cpx

# Verify exact gradient of joint_casc_obj_grad!
x_test, nr_t, nc_t = init_from_M16_drop(('cpx', 5))
v0, g0 = joint_casc_obj_grad(x_test, nr_t, nc_t, include_zr=True)
eps = 1e-7
gerrs = []
for idx in [0, nr_t, nr_t+1, nr_t+2*nc_t+5, len(x_test)-1]:
    xp = x_test.copy(); xp[idx] += eps
    xm = x_test.copy(); xm[idx] -= eps
    fd = (joint_casc_obj_grad(xp, nr_t, nc_t, True)[0] - joint_casc_obj_grad(xm, nr_t, nc_t, True)[0]) / (2*eps)
    gerrs.append(abs(fd - g0[idx]) / max(1e-12, abs(fd), abs(g0[idx])))
print(f"\nJoint cascade exact gradient check: max rel err = {max(gerrs):.2e}, init_obj = {v0:.6e}")

# Also helper to initialize from BT(P11, Q_phys) -> (n_real=8, n_cpx=3)
def init_from_BT(W_mat):
    Q_m = linalg.solve_discrete_lyapunov(M16.T, W_mat)
    ev_q, ec_q = np.linalg.eigh(Q_m)
    U_q = ec_q[:, np.argsort(ev_q)[::-1]]
    Mr0 = U_q[:, :14].T @ M16 @ U_q[:, :14]
    Br0 = U_q[:, :14].T @ B16
    dr0 = U_q[:, :14].T @ d16
    evals, V = np.linalg.eig(Mr0)
    reals, cpx = [], []
    used = [False]*14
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
    p_dyn = np.concatenate([np.array(p_r), np.array(uv), Bd_mod.ravel()])
    n_real, n_cpx = len(reals), len(cpx)
    Fr0 = forward_normal_modal(p_dyn, n_real, n_cpx)
    Yr0 = to_Y(Fr0, fac_mix)
    K0 = linalg.solve(Yr0 @ Yr0.T + 1e-14*np.eye(14), (Y16_mix @ Yr0.T).T, assume_a='pos').T
    return np.concatenate([p_dyn, K0.ravel()]), n_real, n_cpx

# Try several candidate initializations (diverse topologies!) and optimize with L-BFGS-B (maxiter=600)
inits = [
    ("BT(W_static)",   *init_from_BT(W_static)),
    ("Drop cpx[5]",    *init_from_M16_drop(('cpx', 5))),   # drop smallest complex pair (0.62) -> (4,5)
    ("Drop cpx[4]",    *init_from_M16_drop(('cpx', 4))),   # drop (0.72) -> (4,5)
    ("Drop cpx[2]",    *init_from_M16_drop(('cpx', 2))),   # drop (0.80) -> (4,5)
    ("Drop cpx[3]",    *init_from_M16_drop(('cpx', 3))),   # drop (0.79) -> (4,5)
    ("Drop reals 2,3", *init_from_M16_drop(('reals', 2, 3))), # (2,6)
]

best_list = []
for name, x0, nr, nc in inits:
    v_init, _ = joint_casc_obj_grad(x0, nr, nc, True)
    res = optimize.minimize(
        joint_casc_obj_grad, x0, args=(nr, nc, True),
        method='L-BFGS-B', jac=True,
        options={'maxiter': 500, 'ftol': 1e-15, 'gtol': 1e-10, 'maxcor': 40}
    )
    print(f"  Init {name:15s} (nr={nr}, nc={nc}): obj {v_init:.6e} -> {res.fun:.6e} (nit={res.nit}, ||g||={np.max(np.abs(res.jac)):.2e})")
    best_list.append((res.fun, name, res.x, nr, nc))

best_list.sort(key=lambda t: t[0])
best_obj, best_name, best_x, best_nr, best_nc = best_list[0]
print(f"\nBest topology: {best_name} (nr={best_nr}, nc={best_nc}), refining with 1000 more L-BFGS-B iters...")
res_ref = optimize.minimize(
    joint_casc_obj_grad, best_x, args=(best_nr, best_nc, True),
    method='L-BFGS-B', jac=True,
    options={'maxiter': 1000, 'ftol': 1e-15, 'gtol': 1e-11, 'maxcor': 50}
)
print(f"  Refined: obj {best_obj:.6e} -> {res_ref.fun:.6e} (nit={res_ref.nit}, ||g||={np.max(np.abs(res_ref.jac)):.2e})")

# Extract best (Mr, Br, dr, K_casc)
n_dyn = best_nr + 2*best_nc + 14*9
lams, a_c, b_c, Bd = build_normal_modal(res_ref.x[:n_dyn], best_nr, best_nc)
Mr_best = np.zeros((14, 14))
for i in range(best_nr): Mr_best[i, i] = lams[i]
for k in range(best_nc):
    i0 = best_nr + 2*k
    Mr_best[i0, i0] = a_c[k]; Mr_best[i0, i0+1] = b_c[k]
    Mr_best[i0+1, i0] = -b_c[k]; Mr_best[i0+1, i0+1] = a_c[k]
Br_best, dr_best = Bd[:, :8], Bd[:, 8]
K_casc = res_ref.x[n_dyn:].reshape(16, 14)

Fr_best = impulse_tensors(Mr_best, Br_best, dr_best)
Yr_mix = to_Y(Fr_best, fac_mix)
K_unfilt = linalg.solve(Yr_mix @ Yr_mix.T, (Y16_mix @ Yr_mix.T).T, assume_a='pos').T

# Also compute PER-ROW LEAKY-FILTERED optimal readout Cr_leaky for S_A and S_B!
# For unit i with pole z_bar[i], filter F16 and Fr_best through (1 - z_i)/(1 - z_i z^{-1}) (lag 1):
# Solve min_w  0.5 * ||w_16 Y16 - w Yr||^2 + 0.5 * ||w_16 Y16_filt(z_i) - w Yr_filt(z_i)||^2 !
def leaky_filter_F(F_arr, z_pole):
    out = np.zeros_like(F_arr)
    for k in range(1, T_len):
        out[k] = z_pole * out[k - 1] + (1.0 - z_pole) * F_arr[k - 1]
    return out

Cr_leaky = np.zeros_like(C_all @ K_unfilt)
# V_A (0..4) and V_B (52..56): use unfiltered optimal K_unfilt!
Cr_leaky[0:4]   = C_A_V @ K_unfilt
Cr_leaky[52:56] = C_B_V @ K_unfilt
P22_u = Yr_mix @ Yr_mix.T
P12_u = Y16_mix @ Yr_mix.T

for offset, linD, C_S_mat in [(4, linA, C_A_S), (56, linB, C_B_S)]:
    nS = len(linD['z_bar'])
    for i in range(nS):
        zi = linD['z_bar'][i]
        Y16_f = to_Y(leaky_filter_F(F16, zi), fac_mix)
        Yr_f  = to_Y(leaky_filter_F(Fr_best, zi), fac_mix)
        # Blend unfiltered (0.3) + leaky-filtered (0.7) normal equations (purely from weights + analytical G!)
        # Normalize filtered energy to match unfiltered energy so blend weights are scale-consistent
        P22_f = Yr_f @ Yr_f.T
        P12_f = Y16_f @ Yr_f.T
        scale = np.trace(P22_u) / max(1e-15, np.trace(P22_f))
        K_i = linalg.solve(0.3 * P22_u + 0.7 * scale * P22_f, (0.3 * P12_u + 0.7 * scale * P12_f).T, assume_a='pos').T
        for g in range(3):
            row = g * nS + i
            Cr_leaky[offset + row] = C_S_mat[row] @ K_i

# Compare all 3 readout options for Mr_best!
def eval_cascade_report(label, Mr_s, Br_s, dr_s, Cr_s):
    Fr_s = impulse_tensors(Mr_s, Br_s, dr_s)
    print(f"\n--- Cascade Report: {label} (rho={np.max(np.abs(np.linalg.eigvals(Mr_s))):.6f}) ---")
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    for tag, fac in [('ALL', fac_all), ('Q4 ', fac_q4)]:
        Y16 = to_Y(F16, fac); Yr = to_Y(Fr_s, fac)
        parts = []
        for nm, C0, sl, rw in [('V_A', C_A_V, slice(i0,i1), np.ones(4)),
                               ('S_A_w', C_A_S, slice(i1,i2), linA['g_all']),
                               ('V_B', C_B_V, slice(i2,i3), np.ones(4)),
                               ('S_B_w', C_B_S, slice(i3,i4), linB['g_all'])]:
            R = (rw[:, None] * C0) @ Y16 - (rw[:, None] * Cr_s[sl]) @ Yr
            e = np.linalg.norm(R)
            parts.append(f"{nm}={e:.5f}")
        casc = []
        for nm, linD, C_V0, C_S0, slV, slS in [('A', linA, C_A_V, C_A_S, slice(i0,i1), slice(i1,i2)),
                                               ('B', linB, C_B_V, C_B_S, slice(i2,i3), slice(i3,i4))]:
            nS = len(linD['z_bar'])
            dV = np.einsum('ij,tjc->tic', C_V0, F16) - np.einsum('ij,tjc->tic', Cr_s[slV], Fr_s)
            dS = np.einsum('ij,tjc->tic', C_S0, F16) - np.einsum('ij,tjc->tic', Cr_s[slS], Fr_s)
            d_n = dS[:, 2*nS:, :]
            h_n = np.zeros((T_len, nS, 9))
            for k in range(1, T_len):
                h_n[k] = np.einsum('ij,jc->ic', linD['A_SS'], h_n[k-1]) + linD['b_n'][:, None] * d_n[k-1]
            y_n = np.einsum('ij,tjc->tic', linD['V_S'], h_n)
            casc.append(f"{nm}:dV={np.linalg.norm(to_Y(dV,fac)):.5f},yn={np.linalg.norm(to_Y(y_n,fac)):.5f},coh={np.linalg.norm(to_Y(dV+y_n,fac)):.5f}")
        print(f"  [{tag}] " + " | ".join(parts) + " || " + " | ".join(casc))

eval_cascade_report("v2a: Casc-Opt + K_casc",   Mr_best, Br_best, dr_best, C_all @ K_casc)
eval_cascade_report("v2b: Casc-Opt + K_unfilt", Mr_best, Br_best, dr_best, C_all @ K_unfilt)
eval_cascade_report("v2c: Casc-Opt + Cr_leaky", Mr_best, Br_best, dr_best, Cr_leaky)

# Embed and save all 3 candidates!
def save_candidate(path, Mr_s, Br_s, dr_s, Cr_s, alpha=1e-4):
    Fr_s = impulse_tensors(Mr_s, Br_s, dr_s)
    Yr_a = to_Y(Fr_s, fac_all)
    P22_a = Yr_a @ Yr_a.T
    L22 = linalg.cholesky(P22_a, lower=True)
    L22_inv = linalg.inv(L22)
    Mw = L22_inv @ Mr_s @ L22
    Bw = L22_inv @ Br_s
    dw = L22_inv @ dr_s
    Cw = Cr_s @ L22
    Ms, Zs = linalg.schur(Mw, output='real')
    Bs = Zs.T @ Bw
    ds = Zs.T @ dw
    Cs = (Cw @ Zs) / alpha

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

    W_ih = np.vstack([W_ir, W_iz, W_in])
    W_hh = np.vstack([W_hr, W_hz, W_hn])
    b_ih = np.concatenate([b_ir, b_iz, b_in])
    b_hh = np.concatenate([b_hr, b_hz, b_hn])
    np.savez(path, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out, c=c_out)
    print(f"Saved {path}: max|W_hh|={np.max(np.abs(W_hh)):.3e}, max|V|={np.max(np.abs(V_out)):.3e}")

save_candidate('/work/cand_v2a.npz', Mr_best, Br_best, dr_best, C_all @ K_casc)
save_candidate('/work/cand_v2b.npz', Mr_best, Br_best, dr_best, C_all @ K_unfilt)
save_candidate('/work/cand_v2c.npz', Mr_best, Br_best, dr_best, Cr_leaky)
