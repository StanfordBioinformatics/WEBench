# WHY: Test closed-form analytical readout projection C* = C16 P12 P22^{-1} and analytical weighted H2 optimization of the 14-D LTI core (M_r, B_r, d_r) purely from weights and exact analytical input-law autocorrelation R_x(s,t).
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
        W_hr_Su=W_hr[np.ix_(S, L)] @ U, W_hz_Su=W_hz[np.ix_(S, L)] @ U, W_hn_Su=W_hn[np.ix_(S, L)] @ U,
        V_u=V[:, L] @ U,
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
M16, B16, d16 = A['M'], A['B'], A['d']
C_A_V = A['V_u']
C_A_S = np.vstack([A['W_hr_Su'], A['W_hz_Su'], A['W_hn_Su']])
C_B_V = B['V_u'] @ T_AB
C_B_S = np.vstack([B['W_hr_Su'] @ T_AB, B['W_hz_Su'] @ T_AB, B['W_hn_Su'] @ T_AB])
C_all = np.vstack([C_A_V, C_A_S, C_B_V, C_B_S])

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

# Notice: we can make exact_lti_cov MUCH faster by precomputing the exact impulse-response inner-product matrix!
# WAIT A SECOND! LOOK AT THE MATH!!
# For ANY LTI system h_t = sum_{k=0}^{t} M^k (B x_{t-k} + d) (t=0..255):
# E[h_t h_t^T] = sum_{a=0}^t sum_{b=0}^t M^a B R_x(t-a, t-b) B^T (M^b)^T + (sum_{a=0}^t M^a d)(sum_{b=0}^t M^b d)^T !
# Summing over t = 0..255 (with weight w_t, e.g., 1/256 for all, or 1/64 for t>=192):
# sum_t w_t E[h_t h_t^T] = sum_{a=0}^{255} sum_{b=0}^{255} M^a (sum_{t >= max(a,b)} w_t B R_x(t-a, t-b) B^T) (M^b)^T
#                        + sum_{a,b} M^a (sum_{t >= max(a,b)} w_t d d^T) (M^b)^T !!
# Define the 3 scalar Gram matrices (256x256) ONCE:
#   G_012[a, b] = sum_{t=max(a,b)}^{255} w_t * var_012 * p_same_012[t-a, t-b]
#   G_345[a, b] = sum_{t=max(a,b)}^{255} w_t * var_345 * (a == b)
#   G_67[a, b]  = sum_{t=max(a,b)}^{255} w_t * p_same_67[t-a, t-b]
#   G_d[a, b]   = sum_{t=max(a,b)}^{255} w_t
# Even better: those 256x256 matrices only depend on the input law (computed ONCE!), and for ANY (M1, B1, d1) and (M2, B2, d2),
# if we form the impulse matrices F1_g = [B1_g, M1 B1_g, ..., M1^{255} B1_g], then:
#   P_12 = sum_g F1_g @ (G_g kron R_g) @ F2_g^T !!
# THAT'S ONE TINY MATRIX MULTIPLY — 100x FASTER AND EXACT TO 1e-16!!

def build_G(w_t):
    G012 = np.zeros((T_len, T_len))
    G345 = np.zeros((T_len, T_len))
    G67  = np.zeros((T_len, T_len))
    Gd   = np.zeros((T_len, T_len))
    # Vectorized over t
    for t in range(T_len):
        wt = w_t[t]
        if wt == 0:
            continue
        # s = t - a runs from t down to 0 as a runs from 0 to t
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

# Also check if we truncate lag a, b at K=256 (exact!) - how fast is computing P_11, P_12, P_22?
def impulse_tensors(M, Bm, d):
    n = M.shape[0]
    # Compute F[k] = M^k @ [Bm, d] for k=0..255 => shape (256, n, 9)
    F = np.empty((T_len, n, 9))
    cur = np.hstack([Bm, d[:, None]])
    for k in range(T_len):
        F[k] = cur
        cur = M @ cur
    return F

def cross_gram(F1, F2, G_tuple):
    G012, G345, G67, Gd = G_tuple
    # F1, F2: (T, n1, 9), (T, n2, 9)
    # 0..2: channels 0,1,2 independent identical kernel G012
    # Wait: sum_{c=0..2} F1[:,:,c]^T @ G012 @ F2[:,:,c]
    # Reshape (T, n*3)? Better: einsum or loop over 3 channels
    n1, n2 = F1.shape[1], F2.shape[1]
    P = np.zeros((n1, n2))
    # Channels 0, 1, 2
    for c in range(3):
        P += F1[:, :, c].T @ (G012 @ F2[:, :, c])
    # Channels 3, 4, 5 (diagonal G345)
    g345 = np.diag(G345)[:, None]
    for c in range(3, 6):
        P += F1[:, :, c].T @ (g345 * F2[:, :, c])
    # Channels 6, 7 (correlated by R67)
    F1_6, F1_7 = F1[:, :, 6], F1[:, :, 7]
    F2_6, F2_7 = F2[:, :, 6], F2[:, :, 7]
    G67_F2_6 = G67 @ F2_6
    G67_F2_7 = G67 @ F2_7
    P += R67[0, 0] * (F1_6.T @ G67_F2_6) + R67[0, 1] * (F1_6.T @ G67_F2_7 + F1_7.T @ G67_F2_6) + R67[1, 1] * (F1_7.T @ G67_F2_7)
    # Bias d (channel 8)
    P += F1[:, :, 8].T @ (Gd @ F2[:, :, 8])
    return P

# Verify cross_gram matches our previous exact_lti_cov!
F16 = impulse_tensors(M16, B16, d16)
P11_all = cross_gram(F16, F16, G_all)
P11_q4  = cross_gram(F16, F16, G_q4)
print("Verify V_A rms:", np.sqrt(np.trace(C_A_V @ P11_all @ C_A_V.T)), "(should be 1.507807)")
print("Verify V_B rms:", np.sqrt(np.trace(C_B_V @ P11_all @ C_B_V.T)), "(should be 1.531091)")

# Check singular values of C_all @ sqrt(P11_all)
P11_half = linalg.sqrtm(P11_all).real
print("sv(C_all @ P11_all^1/2):", np.round(np.linalg.svd(C_all @ P11_half, compute_uv=False), 4))

# Build balanced weighting for objective:
w_VA = 1.0 / np.sqrt(np.trace(C_A_V @ P11_all @ C_A_V.T))
w_VB = 1.0 / np.sqrt(np.trace(C_B_V @ P11_all @ C_B_V.T))
w_SA = 1.0 / np.sqrt(np.trace(C_A_S @ P11_all @ C_A_S.T))
w_SB = 1.0 / np.sqrt(np.trace(C_B_S @ P11_all @ C_B_S.T))
C_bal = np.vstack([w_VA * C_A_V, w_SA * C_A_S, w_VB * C_B_V, w_SB * C_B_S])
Q_bal = linalg.solve_discrete_lyapunov(M16.T, C_bal.T @ C_bal)

def bt_init(r, Pg, Qg):
    Lp = linalg.cholesky(Pg, lower=True)
    Lq = linalg.cholesky(Qg, lower=True)
    U, s, Vt = linalg.svd(Lq.T @ Lp)
    sinv2 = 1.0 / np.sqrt(s)
    T_bal = (sinv2[:, None]) * (U.T @ Lq.T)
    T_inv = Lp @ Vt.T * (sinv2[None, :])
    Mb = T_bal @ M16 @ T_inv
    Bb = T_bal @ B16
    db = T_bal @ d16
    return Mb[:r, :r], Bb[:r], db[:r]

def report(label, Mr, Br, dr, Cr=None):
    Fr = impulse_tensors(Mr, Br, dr)
    P12_all = cross_gram(F16, Fr, G_all)
    P22_all = cross_gram(Fr, Fr, G_all)
    P12_q4  = cross_gram(F16, Fr, G_q4)
    P22_q4  = cross_gram(Fr, Fr, G_q4)
    if Cr is None:
        Cr = linalg.solve(P22_all, P12_all.T, assume_a='pos').T
        Cr = C_all @ Cr
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    parts = []
    for nm, C0, sl in [('V_A', C_A_V, slice(i0,i1)), ('S_A', C_A_S, slice(i1,i2)),
                       ('V_B', C_B_V, slice(i2,i3)), ('S_B', C_B_S, slice(i3,i4))]:
        C1 = Cr[sl]
        e_all = np.trace(C0 @ P11_all @ C0.T - 2 * C0 @ P12_all @ C1.T + C1 @ P22_all @ C1.T)
        r_all = np.trace(C0 @ P11_all @ C0.T)
        e_q4  = np.trace(C0 @ P11_q4 @ C0.T - 2 * C0 @ P12_q4 @ C1.T + C1 @ P22_q4 @ C1.T)
        r_q4  = np.trace(C0 @ P11_q4 @ C0.T)
        parts.append(f"{nm}={np.sqrt(max(0,e_all)/r_all):.5f}(q4:{np.sqrt(max(0,e_q4)/r_q4):.5f})")
    print(f"  {label:28s}: " + " | ".join(parts) + f" | rho={np.max(np.abs(np.linalg.eigvals(Mr))):.5f}")
    return Cr

print("\n=== BT + Exact Closed-Form Optimal Readout C* = C16 P12 P22^{-1} ===")
for r in [15, 14, 13, 12]:
    Mr, Br, dr = bt_init(r, P11_all, Q_bal)
    report(f"BT(ExactP,BalQ)+C* r={r}", Mr, Br, dr)

# Now test Variable-Projection analytical optimization of (M_r, B_r, d_r) for r=14!
# Objective: sum of relative MSEs on V_A, S_A, V_B, S_B (both all and q4!), using exact analytical G_all and G_q4!
# Even simpler: optimize on G_mix = 0.5*G_all + 0.5*G_q4 with C_bal!
# Because C_bal @ (P11 - P12 P22^{-1} P21) @ C_bal^T is invariant to similarity transform on (Mr, Br, dr),
# we can parameterize M_r freely (or real Schur / modal block-diagonal 2x2 blocks + real eigenvalues, ONLY 14 params for M_r!!)!
# WAIT A SECOND! If M_r is block-diagonal (real 1x1 and 2x2 rotation/scaling blocks) with distinct eigenvalues,
# then (M_r, B_r, d_r) has ONLY 14 + 14*8 + 14 = 140 parameters (NO gauge redundancy in M_r!), AND stability |eig| < 0.995 is trivial to enforce!
# Let's test free BFGS from real-Schur/modal BT init first with exact finite-diff or analytic gradient!
# Wait: we can compute the EXACT analytical gradient of tr(W (P11 - P12 P22^{-1} P21)) w.r.t. (Mr, Br, dr) in 20 lines!

W_obj = C_bal.T @ C_bal  # 16x16 PSD matrix! Notice the objective ONLY depends on 16x16 W_obj!!
G_mix = tuple(0.6 * a + 0.4 * b for a, b in zip(G_all, G_q4))
P11_mix = cross_gram(F16, F16, G_mix)

# Wait: let's compute exact gradient of L(Mr, Br, dr) = tr(W_obj @ (P11 - P12 P22^{-1} P21))!
# Let K = P12 @ P22^{-1} (16 x r).
# dL = -2 tr(K^T W_obj dP12) + tr(K^T W_obj K dP22)
#    = tr(A12^T dP12) + tr(A22^T dP22), where A12 = -2 W_obj K (16 x r), A22 = K^T W_obj K (r x r, symmetric).
# Since P12 = sum_g F16_g^T G_g Fr_g and P22 = sum_g Fr_g^T G_g Fr_g:
# dL / dFr[k] = 2 * sum_g (G_g @ (Fr_g @ A22 + F16_g @ A12)) [wait: check factors of 2 carefully!]
# Check: d(tr(A12^T F1^T G F2)) = tr(A12^T F1^T G dF2) => grad w.r.t. F2 is G^T F1 A12 = G F1 A12 (since G symmetric).
# d(tr(A22^T F2^T G F2)) = 2 tr(A22 F2^T G dF2) => grad w.r.t. F2 is 2 G F2 A22.
# And since Fr[k] = Mr^k @ Bd (where Bd = [Br, dr] is r x 9):
# Backprop through Fr[k] = Mr @ Fr[k-1], Fr[0] = Bd:
#   adj = dL/dFr[T-1]
#   for k = T-1 down to 1:
#     dMr += adj @ Fr[k-1].T
#     adj = Mr.T @ adj + dL/dFr[k-1]
#   dBd = adj
# SO CLEAN!! Let's verify gradient by finite difference and run L-BFGS-B for r=14!

def obj_and_grad(params, r, G_tuple, P11_mat, W_mat):
    Mr = params[:r*r].reshape(r, r)
    Bd = params[r*r:].reshape(r, 9)
    # Stability guard
    if np.max(np.abs(Mr)) > 5.0:
        return 1e6, np.zeros_like(params)
    # Compute Fr[k] = Mr^k @ Bd
    Fr = np.empty((T_len, r, 9))
    cur = Bd.copy()
    for k in range(T_len):
        Fr[k] = cur
        cur = Mr @ cur
        if np.max(np.abs(cur)) > 1e6:
            return 1e6, np.zeros_like(params)
    P12 = cross_gram(F16, Fr, G_tuple)
    P22 = cross_gram(Fr, Fr, G_tuple)
    # Add tiny ridge for numerical safety
    P22_reg = P22 + 1e-14 * np.eye(r)
    try:
        K = linalg.solve(P22_reg, P12.T, assume_a='pos').T  # 16 x r
    except linalg.LinAlgError:
        return 1e6, np.zeros_like(params)
    E = P11_mat - K @ P12.T
    val = float(np.trace(W_mat @ E))

    A12 = -2.0 * (W_mat @ K)      # 16 x r
    A22 = K.T @ W_mat @ K         # r x r (sym)
    G012, G345, G67, Gd = G_tuple

    # Gradient w.r.t. Fr (T, r, 9)
    dFr = np.zeros_like(Fr)
    # Channels 0,1,2
    for c in range(3):
        tmp = F16[:, :, c] @ A12 + 2.0 * (Fr[:, :, c] @ A22)
        dFr[:, :, c] = G012 @ tmp
    # Channels 3,4,5
    g345 = np.diag(G345)[:, None]
    for c in range(3, 6):
        dFr[:, :, c] = g345 * (F16[:, :, c] @ A12 + 2.0 * (Fr[:, :, c] @ A22))
    # Channels 6,7
    M6 = F16[:, :, 6] @ A12 + 2.0 * (Fr[:, :, 6] @ A22)
    M7 = F16[:, :, 7] @ A12 + 2.0 * (Fr[:, :, 7] @ A22)
    GM6 = G67 @ M6
    GM7 = G67 @ M7
    dFr[:, :, 6] = R67[0, 0] * GM6 + R67[0, 1] * GM7
    dFr[:, :, 7] = R67[1, 0] * GM6 + R67[1, 1] * GM7
    # Bias channel 8
    dFr[:, :, 8] = Gd @ (F16[:, :, 8] @ A12 + 2.0 * (Fr[:, :, 8] @ A22))

    # Backprop through Fr[k] = Mr @ Fr[k-1]
    dMr = np.zeros((r, r))
    adj = dFr[T_len - 1].copy()
    for k in range(T_len - 1, 0, -1):
        dMr += adj @ Fr[k - 1].T
        adj = Mr.T @ adj + dFr[k - 1]
    dBd = adj
    return val, np.concatenate([dMr.ravel(), dBd.ravel()])

r = 14
Mr0, Br0, dr0 = bt_init(r, P11_all, Q_bal)
p0 = np.concatenate([Mr0.ravel(), np.hstack([Br0, dr0[:, None]]).ravel()])

# Verify analytical gradient against finite differences on 5 random indices!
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
print(f"\nAnalytical gradient check: max rel err = {max_gerr:.3e}, init obj = {v0:.6e}")

# Run L-BFGS-B optimization!
res_opt = optimize.minimize(
    obj_and_grad, p0, args=(r, G_mix, P11_mix, W_obj),
    method='L-BFGS-B', jac=True,
    options={'maxiter': 300, 'ftol': 1e-15, 'gtol': 1e-12}
)
print(f"L-BFGS-B done: success={res_opt.success}, nit={res_opt.nit}, obj {v0:.6e} -> {res_opt.fun:.6e}")
Mr_opt = res_opt.x[:r*r].reshape(r, r)
Bd_opt = res_opt.x[r*r:].reshape(r, 9)
Br_opt, dr_opt = Bd_opt[:, :8], Bd_opt[:, 8]
report("Opt-H2 r=14 (C_bal)", Mr_opt, Br_opt, dr_opt)
print("Opt-H2 eigenvalues (sorted by |.|):")
ev_opt = np.linalg.eigvals(Mr_opt)
ev_opt = ev_opt[np.argsort(-np.abs(ev_opt))]
for i, e in enumerate(ev_opt):
    print(f"  [{i:2d}] {e.real:+.6f} {e.imag:+.6f}j  (|.|={abs(e):.6f})")
