# WHY: Perform well-conditioned analytical H2 optimization of the 14-D shared LTI core (purely from weights and exact analytical autocorrelation R_x(s,t)), embed it with exact S_A (16) and S_B (14) into a 44-unit GRU, and save to /work/cand_v1.npz.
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

# Exact analytical autocorrelation kernels for T=256
T_len = 256
var_012 = np.mean((np.arange(-64, 65) / 64.0)**2)
renew = np.zeros(T_len)
renew[0] = 1.0
for t in range(1, T_len):
    lo, hi = max(0, t - 48), t - 8
    if hi >= lo:
        renew[t] = np.sum(renew[lo:hi+1]) / 41.0
p_same_012 = np.zeros((T_len, T_len))
for s in range(T_len):
    for t in range(s, T_len):
        u = np.arange(s + 1)
        d = t - u
        prob_gt = np.where(d < 8, 1.0, np.where(d >= 48, 0.0, (48.0 - d) / 41.0))
        val = np.dot(renew[:s+1], prob_gt)
        p_same_012[s, t] = p_same_012[t, s] = val

ks = np.arange(16, 65)
var_345 = np.mean(ks * (ks + 1) / (3.0 * 64.0**2))

p_st = np.zeros((T_len, 4))
p_st[0] = [23/24, 1/72, 1/72, 1/72]
P_tr = np.array([[23/24, 1/72, 1/72, 1/72],
                 [23/24, 1/72, 1/72, 1/72],
                 [0.0,   1.0,  0.0,  0.0 ],
                 [0.0,   0.0,  1.0,  0.0 ]])
for t in range(1, T_len):
    p_st[t] = p_st[t-1] @ P_tr
p_same_67 = np.zeros((T_len, T_len))
for s in range(T_len):
    p_same_67[s, s] = p_st[s, 1] + p_st[s, 2] + p_st[s, 3]
    if s + 1 < T_len:
        p_same_67[s, s+1] = p_same_67[s+1, s] = p_st[s, 2] + p_st[s, 3]
    if s + 2 < T_len:
        p_same_67[s, s+2] = p_same_67[s+2, s] = p_st[s, 3]
Ea2_67 = np.mean((np.arange(32, 65) / 64.0)**2)
R67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])

def build_G(w_t):
    G012 = np.zeros((T_len, T_len))
    G345 = np.zeros((T_len, T_len))
    G67  = np.zeros((T_len, T_len))
    Gd   = np.zeros((T_len, T_len))
    for t in range(T_len):
        wt = w_t[t]
        if wt == 0:
            continue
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

# First whiten the 16-dim system using exact P11_all so P11 = I_16 (well-conditioned!)
F16_raw = impulse_tensors(M16_raw, B16_raw, d16_raw)
P11_raw = cross_gram(F16_raw, F16_raw, G_all)
Lp = linalg.cholesky(P11_raw, lower=True)  # P11_raw = Lp @ Lp.T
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
print("Check ||P11_all - I||:", np.linalg.norm(P11_all - np.eye(16)))

# Balanced weighting across the 4 readout groups (slightly prioritizing V_A, V_B since they feed directly to outputs)
w_VA = 1.5 / np.sqrt(np.trace(C_A_V @ P11_all @ C_A_V.T))
w_VB = 1.5 / np.sqrt(np.trace(C_B_V @ P11_all @ C_B_V.T))
w_SA = 1.0 / np.sqrt(np.trace(C_A_S @ P11_all @ C_A_S.T))
w_SB = 1.0 / np.sqrt(np.trace(C_B_S @ P11_all @ C_B_S.T))
C_bal = np.vstack([w_VA * C_A_V, w_SA * C_A_S, w_VB * C_B_V, w_SB * C_B_S])
W_obj = C_bal.T @ C_bal

# Initialize r=14 via balanced truncation in whitened coordinates (P = I, Q = lyap(M16^T, W_obj))
Q_bal = linalg.solve_discrete_lyapunov(M16.T, W_obj)
evals_q, evecs_q = np.linalg.eigh(Q_bal)
idx_q = np.argsort(evals_q)[::-1]
U_bal = evecs_q[:, idx_q]
# In coordinates U_bal^T s, P = I and Q = diag(evals_q)!
r = 14
Mr0 = U_bal[:, :r].T @ M16 @ U_bal[:, :r]
Br0 = U_bal[:, :r].T @ B16
dr0 = U_bal[:, :r].T @ d16

def obj_and_grad(params, r, G_tuple, P11_mat, W_mat):
    Mr = params[:r*r].reshape(r, r)
    Bd = params[r*r:].reshape(r, 9)
    if np.max(np.abs(Mr)) > 10.0:
        return 1e6, np.zeros_like(params)
    Fr = np.empty((T_len, r, 9))
    cur = Bd.copy()
    for k in range(T_len):
        Fr[k] = cur
        cur = Mr @ cur
        if np.max(np.abs(cur)) > 1e6:
            return 1e6, np.zeros_like(params)
    P12 = cross_gram(F16, Fr, G_tuple)
    P22 = cross_gram(Fr, Fr, G_tuple)
    try:
        K = linalg.solve(P22, P12.T, assume_a='pos').T
    except linalg.LinAlgError:
        return 1e6, np.zeros_like(params)
    E = P11_mat - K @ P12.T
    val = float(np.trace(W_mat @ E))

    A12 = -2.0 * (W_mat @ K)
    A22 = K.T @ W_mat @ K
    G012, G345, G67, Gd = G_tuple

    dFr = np.zeros_like(Fr)
    for c in range(3):
        dFr[:, :, c] = G012 @ (F16[:, :, c] @ A12 + 2.0 * (Fr[:, :, c] @ A22))
    g345 = np.diag(G345)[:, None]
    for c in range(3, 6):
        dFr[:, :, c] = g345 * (F16[:, :, c] @ A12 + 2.0 * (Fr[:, :, c] @ A22))
    M6 = F16[:, :, 6] @ A12 + 2.0 * (Fr[:, :, 6] @ A22)
    M7 = F16[:, :, 7] @ A12 + 2.0 * (Fr[:, :, 7] @ A22)
    GM6 = G67 @ M6
    GM7 = G67 @ M7
    dFr[:, :, 6] = R67[0, 0] * GM6 + R67[0, 1] * GM7
    dFr[:, :, 7] = R67[1, 0] * GM6 + R67[1, 1] * GM7
    dFr[:, :, 8] = Gd @ (F16[:, :, 8] @ A12 + 2.0 * (Fr[:, :, 8] @ A22))

    dMr = np.zeros((r, r))
    adj = dFr[T_len - 1].copy()
    for k in range(T_len - 1, 0, -1):
        dMr += adj @ Fr[k - 1].T
        adj = Mr.T @ adj + dFr[k - 1]
    dBd = adj
    return val, np.concatenate([dMr.ravel(), dBd.ravel()])

p0 = np.concatenate([Mr0.ravel(), np.hstack([Br0, dr0[:, None]]).ravel()])
v0, g0 = obj_and_grad(p0, r, G_mix, P11_mix, W_obj)
eps = 1e-7
max_gerr = 0.0
for idx in [0, 15, 100, r*r + 3, r*r + 9*r - 1]:
    pp = p0.copy(); pp[idx] += eps
    pm = p0.copy(); pm[idx] -= eps
    vp, _ = obj_and_grad(pp, r, G_mix, P11_mix, W_obj)
    vm, _ = obj_and_grad(pm, r, G_mix, P11_mix, W_obj)
    fd = (vp - vm) / (2 * eps)
    rel = abs(fd - g0[idx]) / max(1e-12, abs(fd), abs(g0[idx]))
    max_gerr = max(max_gerr, rel)
print(f"Whitened gradient check: max rel err = {max_gerr:.3e}, init obj = {v0:.6e}")

res_opt = optimize.minimize(
    obj_and_grad, p0, args=(r, G_mix, P11_mix, W_obj),
    method='L-BFGS-B', jac=True,
    options={'maxiter': 800, 'ftol': 1e-15, 'gtol': 1e-12}
)
print(f"L-BFGS-B done: success={res_opt.success}, nit={res_opt.nit}, obj {v0:.6e} -> {res_opt.fun:.6e}, msg={res_opt.message}")

Mr = res_opt.x[:r*r].reshape(r, r)
Bd = res_opt.x[r*r:].reshape(r, 9)
Br, dr = Bd[:, :8], Bd[:, 8]

# Compute closed-form optimal readout C_r on G_mix (and check errors on G_all and G_q4)
Fr = impulse_tensors(Mr, Br, dr)
P12_mix = cross_gram(F16, Fr, G_mix)
P22_mix = cross_gram(Fr, Fr, G_mix)
K_opt = linalg.solve(P22_mix, P12_mix.T, assume_a='pos').T
Cr = C_all @ K_opt

P12_all = cross_gram(F16, Fr, G_all)
P22_all = cross_gram(Fr, Fr, G_all)
P12_q4  = cross_gram(F16, Fr, G_q4)
P22_q4  = cross_gram(Fr, Fr, G_q4)
i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
for nm, C0, sl in [('V_A', C_A_V, slice(i0,i1)), ('S_A', C_A_S, slice(i1,i2)),
                   ('V_B', C_B_V, slice(i2,i3)), ('S_B', C_B_S, slice(i3,i4))]:
    C1 = Cr[sl]
    e_all = np.trace(C0 @ P11_all @ C0.T - 2 * C0 @ P12_all @ C1.T + C1 @ P22_all @ C1.T)
    r_all = np.trace(C0 @ P11_all @ C0.T)
    e_q4  = np.trace(C0 @ P11_q4 @ C0.T - 2 * C0 @ P12_q4 @ C1.T + C1 @ P22_q4 @ C1.T)
    r_q4  = np.trace(C0 @ P11_q4 @ C0.T)
    print(f"  {nm}: rel_all = {np.sqrt(max(0,e_all)/r_all):.5f}, rel_q4 = {np.sqrt(max(0,e_q4)/r_q4):.5f}")

# Re-balance / normalize coordinates of (Mr, Br, dr, Cr) cleanly for GRU embedding!
# Put Mr in orthogonal real Schur form OR whiten P22_all = I_14, then scale by alpha = 1e-4!
# Wait: compare ||M_tilde|| in whitened P22_all=I vs orthogonal Schur form!
L22 = linalg.cholesky(P22_all, lower=True)
L22_inv = linalg.inv(L22)
Mw = L22_inv @ Mr @ L22
Bw = L22_inv @ Br
dw = L22_inv @ dr
Cw = Cr @ L22
print(f"\nWhitened 14-D core check: ||Mw||_F={np.linalg.norm(Mw):.4f}, max|Mw|={np.max(np.abs(Mw)):.4f}, "
      f"max|Bw|={np.max(np.abs(Bw)):.4f}, max|dw|={np.max(np.abs(dw)):.4f}, max|Cw|={np.max(np.abs(Cw)):.4f}")
# Even better: take real Schur decomposition of Mw? Wait: Schur preserves ||.||_2 and keeps P22 = I (orthogonal Q!)
# AND makes Mw quasi-upper-triangular! Let's check:
T_schur, Z_schur = linalg.schur(Mw, output='real')
Ms = T_schur
Bs = Z_schur.T @ Bw
ds = Z_schur.T @ dw
Cs = Cw @ Z_schur
print(f"Schur-whitened 14-D core: max|Ms|={np.max(np.abs(Ms)):.4f}, max|Bs|={np.max(np.abs(Bs)):.4f}, "
      f"max|ds|={np.max(np.abs(ds)):.4f}, max|Cs|={np.max(np.abs(Cs)):.4f}")

# Embed into 44-unit GRU!
# Choose alpha = 1e-4 (so each L unit has RMS = 1e-4 => cubic tanh error ~ (1e-4)^2/3 ~ 3e-9!)
# Choose z_0 = sig(0) = 0.5 (b_iz = b_hz = 0), r_0 = sig(2.0) (~0.8808, b_ir = 2.0, b_hr = 0.0)
alpha = 1e-4
b_r0 = 2.0
r0 = sigmoid(b_r0)
b_z0 = 0.0
z0 = sigmoid(b_z0)

H = 44
nL, nSA, nSB = 14, 16, 14
slL = slice(0, nL)
slA = slice(nL, nL + nSA)
slB = slice(nL + nSA, H)

W_ir = np.zeros((H, 8)); W_iz = np.zeros((H, 8)); W_in = np.zeros((H, 8))
W_hr = np.zeros((H, H)); W_hz = np.zeros((H, H)); W_hn = np.zeros((H, H))
b_ir = np.zeros(H); b_iz = np.zeros(H); b_in = np.zeros(H)
b_hr = np.zeros(H); b_hz = np.zeros(H); b_hn = np.zeros(H)
V_out = np.zeros((8, H))
c_out = np.zeros(8)

# L block (0..13)
b_ir[slL] = b_r0; b_hr[slL] = 0.0
b_iz[slL] = b_z0; b_hz[slL] = 0.0
W_in[slL, :] = (alpha / (1.0 - z0)) * Bs
b_in[slL]    = (alpha / (1.0 - z0)) * ds
b_hn[slL]    = 0.0
W_hn[slL, slL] = (Ms - z0 * np.eye(nL)) / ((1.0 - z0) * r0)

# Unpack Cs / alpha into V_A, S_A (r, z, n), V_B, S_B (r, z, n)
Cs_scaled = Cs / alpha
Cs_VA = Cs_scaled[0:4]
Cs_SA = Cs_scaled[4:52]
Cs_VB = Cs_scaled[52:56]
Cs_SB = Cs_scaled[56:98]

# S_A block (14..29)
W_ir[slA, :] = A['W_ir_S']; W_iz[slA, :] = A['W_iz_S']; W_in[slA, :] = A['W_in_S']
b_ir[slA] = A['b_ir_S']; b_hr[slA] = A['b_hr_S']
b_iz[slA] = A['b_iz_S']; b_hz[slA] = A['b_hz_S']
b_in[slA] = A['b_in_S']; b_hn[slA] = A['b_hn_S']
W_hr[slA, slA] = A['W_hr_SS']; W_hz[slA, slA] = A['W_hz_SS']; W_hn[slA, slA] = A['W_hn_SS']
W_hr[slA, slL] = Cs_SA[0:nSA]
W_hz[slA, slL] = Cs_SA[nSA:2*nSA]
W_hn[slA, slL] = Cs_SA[2*nSA:3*nSA]

# S_B block (30..43)
W_ir[slB, :] = B['W_ir_S']; W_iz[slB, :] = B['W_iz_S']; W_in[slB, :] = B['W_in_S']
b_ir[slB] = B['b_ir_S']; b_hr[slB] = B['b_hr_S']
b_iz[slB] = B['b_iz_S']; b_hz[slB] = B['b_hz_S']
b_in[slB] = B['b_in_S']; b_hn[slB] = B['b_hn_S']
W_hr[slB, slB] = B['W_hr_SS']; W_hz[slB, slB] = B['W_hz_SS']; W_hn[slB, slB] = B['W_hn_SS']
W_hr[slB, slL] = Cs_SB[0:nSB]
W_hz[slB, slL] = Cs_SB[nSB:2*nSB]
W_hn[slB, slL] = Cs_SB[2*nSB:3*nSB]

# Output head
V_out[0:4, slL] = Cs_VA
V_out[0:4, slA] = A['V_S']
c_out[0:4] = A['c']

V_out[4:8, slL] = Cs_VB
V_out[4:8, slB] = B['V_S']
c_out[4:8] = B['c']

W_ih = np.vstack([W_ir, W_iz, W_in])
W_hh = np.vstack([W_hr, W_hz, W_hn])
b_ih = np.concatenate([b_ir, b_iz, b_in])
b_hh = np.concatenate([b_hr, b_hz, b_hn])

print("\nCandidate tensor summary:")
for nm, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V_out), ('c', c_out)]:
    print(f"  {nm:4s}: shape={arr.shape}, dtype={arr.dtype}, maxabs={np.max(np.abs(arr)):.4e}, finite={np.all(np.isfinite(arr))}")

np.savez('/work/cand_v1.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out, c=c_out)
print("Saved /work/cand_v1.npz")
