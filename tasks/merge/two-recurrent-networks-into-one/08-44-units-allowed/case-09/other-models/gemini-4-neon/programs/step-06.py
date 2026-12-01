# WHY: Inspect channel structure and W_hn_SS rank in S_A/S_B, compute exact analytical input-law autocorrelation R_x(s,t), and evaluate exact analytical LTI reduction errors for r=15,14,13,12.
import numpy as np
from scipy import linalg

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
        W_ir_S=W_ir[S], W_iz_S=W_iz[S], W_in_S=W_in[S],
        W_hr_SS=W_hr[np.ix_(S, S)], W_hz_SS=W_hz[np.ix_(S, S)], W_hn_SS=W_hn[np.ix_(S, S)],
        W_hr_Su=W_hr[np.ix_(S, L)] @ U, W_hz_Su=W_hz[np.ix_(S, L)] @ U, W_hn_Su=W_hn[np.ix_(S, L)] @ U,
        b_r_S=b_ir[S]+b_hr[S], b_z_S=b_iz[S]+b_hz[S], b_in_S=b_in[S], b_hn_S=b_hn[S],
        V_S=V[:, S], V_u=V[:, L] @ U, c=W[f'{prefix}_c'],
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

# 1. Inspect channel norms and W_hn_SS smallest singular values
print("=== Channel-wise norms (channels 0..7) ===")
print("  B16 col norms (L core):", np.round(np.linalg.norm(A['B'], axis=0), 5))
for name, D in [('A', A), ('B', B)]:
    print(f"  {name} W_ir_S col norms:", np.round(np.linalg.norm(D['W_ir_S'], axis=0), 3))
    print(f"  {name} W_iz_S col norms:", np.round(np.linalg.norm(D['W_iz_S'], axis=0), 3))
    print(f"  {name} W_in_S col norms:", np.round(np.linalg.norm(D['W_in_S'], axis=0), 3))
    sv = np.linalg.svd(D['W_hn_SS'], compute_uv=False)
    print(f"  {name} W_hn_SS smallest 4 sv: {sv[-4:]}")

# Check if any L-core modes only respond to specific channels
# Compute per-channel Gramian P_ch for ch = 0..7
M16, B16, d16 = A['M'], A['B'], A['d']
C_A_V = A['V_u']
C_A_S = np.vstack([A['W_hr_Su'], A['W_hz_Su'], A['W_hn_Su']])
C_B_V = B['V_u'] @ T_AB
C_B_S = np.vstack([B['W_hr_Su'] @ T_AB, B['W_hz_Su'] @ T_AB, B['W_hn_Su'] @ T_AB])

print("\n=== Per-channel H2 contribution through 16-dim L core ===")
for ch in range(8):
    P_ch = linalg.solve_discrete_lyapunov(M16, np.outer(B16[:, ch], B16[:, ch]))
    print(f"  ch {ch}: ||V_A||_H2={np.sqrt(np.trace(C_A_V @ P_ch @ C_A_V.T)):.4f}, "
          f"||S_A||_H2={np.sqrt(np.trace(C_A_S @ P_ch @ C_A_S.T)):.4f}, "
          f"||V_B||_H2={np.sqrt(np.trace(C_B_V @ P_ch @ C_B_V.T)):.4f}, "
          f"||S_B||_H2={np.sqrt(np.trace(C_B_S @ P_ch @ C_B_S.T)):.4f}")

# 2. Exact analytical autocorrelation R_x(s, t) for 0 <= s, t < 256 of the public input law!
T_len = 256

# Channels 0,1,2: piecewise constant, segment lengths iid Uniform{8..48}, value Uniform on {-64/64 .. 64/64}
vals_012 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_012**2)  # exact variance

# Exact probability p_same(s, t) that steps s and t (0-indexed) lie in the SAME segment:
# Renewal process starting at t=0: let renew[t] = P(new segment starts at step t), with renew[0] = 1.
# For t >= 1: renew[t] = sum_{L=8}^{48} (1/41) * renew[t - L] (for t - L >= 0).
# Then for s <= t, s and t are in the same segment iff the segment starting at some u <= s has length L > t - u:
# P(same segment for s <= t) = sum_{u=0}^{s} renew[u] * P(L > t - u).
renew = np.zeros(T_len)
renew[0] = 1.0
for t in range(1, T_len):
    lo = max(0, t - 48)
    hi = t - 8
    if hi >= lo:
        renew[t] = np.sum(renew[lo:hi+1]) / 41.0

p_same_012 = np.zeros((T_len, T_len))
for s in range(T_len):
    for t in range(s, T_len):
        # u from 0 to s: need L >= (t - u) + 1 => number of valid L in {8..48} is max(0, min(41, 48 - (t - u)))
        u = np.arange(s + 1)
        d = t - u  # >= 0
        # P(L > d): if d < 8 -> 1.0; if d >= 48 -> 0.0; else (48 - d)/41
        prob_gt = np.where(d < 8, 1.0, np.where(d >= 48, 0.0, (48.0 - d) / 41.0))
        val = np.dot(renew[:s+1], prob_gt)
        p_same_012[s, t] = val
        p_same_012[t, s] = val

# Channels 3,4,5: a uniform on multiples of 1/64 in [1/4, 1] => k in {16..64}, a = k/64.
# Given a = k/64, each step iid uniform on {-k..k}/64, so E[x^2 | k] = k(k+1)/(3 * 64^2).
ks = np.arange(16, 65)
var_345 = np.mean(ks * (ks + 1) / (3.0 * 64.0**2))

# Channels 6,7: correlated pulses.
# At each step with no pulse in progress, pulse starts with prob 1/24, lasts L in {1,2,3} equally likely.
# Markov chain for pulse state at step t:
# States: 0 = idle (not in pulse), 1 = in pulse with 0 more steps after t (last step of pulse),
#         2 = in pulse with 1 more step after t, 3 = in pulse with 2 more steps after t.
# At step t=0, no pulse was in progress before step 0, so at t=0:
#   idle with prob 23/24; start L=1 (state 1) with prob 1/72; start L=2 (state 2) with prob 1/72; start L=3 (state 3) with prob 1/72.
# Transition from t to t+1:
#   from state 3 -> state 2 (prob 1) [same pulse]
#   from state 2 -> state 1 (prob 1) [same pulse]
#   from state 1 -> at t+1 no pulse in progress! So prob 23/24 -> 0, 1/72 -> 1, 1/72 -> 2, 1/72 -> 3 [NEW pulse if nonzero]
#   from state 0 -> prob 23/24 -> 0, 1/72 -> 1, 1/72 -> 2, 1/72 -> 3 [NEW pulse if nonzero]
# Note: state 0 and state 1 have identical outgoing transitions!
# Let p_state[t, st] be P(state at step t = st).
p_st = np.zeros((T_len, 4))
p_st[0] = [23/24, 1/72, 1/72, 1/72]
P_trans = np.array([
    [23/24, 1/72, 1/72, 1/72],
    [23/24, 1/72, 1/72, 1/72],
    [0.0,   1.0,  0.0,  0.0 ],
    [0.0,   0.0,  1.0,  0.0 ],
])
for t in range(1, T_len):
    p_st[t] = p_st[t-1] @ P_trans

# Probability that s and t (s <= t) are in the SAME pulse:
# d=0: P(state in {1,2,3}) = p_st[s,1]+p_st[s,2]+p_st[s,3]
# d=1: P(state at s in {2,3}) = p_st[s,2]+p_st[s,3]
# d=2: P(state at s == 3) = p_st[s,3]
# d>=3: 0
p_same_67 = np.zeros((T_len, T_len))
for s in range(T_len):
    p_same_67[s, s] = p_st[s, 1] + p_st[s, 2] + p_st[s, 3]
    if s + 1 < T_len:
        p_same_67[s, s+1] = p_same_67[s+1, s] = p_st[s, 2] + p_st[s, 3]
    if s + 2 < T_len:
        p_same_67[s, s+2] = p_same_67[s+2, s] = p_st[s, 3]

# During a pulse: |a| uniform on {32..64}/64 => E[a^2]
a_vals = np.arange(32, 65) / 64.0
Ea2_67 = np.mean(a_vals**2)
# Within same pulse: E[x6^2] = Ea2, E[x7^2] = (3/4)*Ea2, E[x6*x7] = (1/2 - 1/4)*Ea2 = (1/4)*Ea2
# Wait: check whether x7 holds a SINGLE value throughout the pulse!
# Context: "during it channel 6 holds a value a, ..., and channel 7 holds a, -a or 0 with probabilities 1/2, 1/4, 1/4."
# Yes, both hold constant values during the pulse!
print(f"\n=== Analytical input law stats ===")
print(f"  var_012 = {var_012:.6f}, var_345 = {var_345:.6f}, steady P(pulse) = {p_same_67[-1,-1]:.6f}, Ea2_67 = {Ea2_67:.6f}")
print(f"  ch6 var (steady) = {p_same_67[-1,-1]*Ea2_67:.6f}, ch7 var = {0.75*p_same_67[-1,-1]*Ea2_67:.6f}, cov(6,7) = {0.25*p_same_67[-1,-1]*Ea2_67:.6f}")

# Compute EXACT time-averaged covariance of h_16(t) over t=1..256 and over t=193..256!
# Since M16 is 16x16 and T=256, we can compute exact sum_{t} E[h_t h_t^T] efficiently!
# Notice: for each channel group, R_x(s, t) is scalar * known 256x256 matrix K_g[s, t] (and for ch6,7 a 2x2 matrix * K_67[s,t])!
# For an LTI system h_t = sum_{s=0}^{t} M^{t-s} B x_s + mu_t (0-indexed t=0..255):
# Let H_g(t) = [M^t B_g, M^{t-1} B_g, ..., B_g, 0, ...]
# Better: let's compute exact E[h_t h_t^T] by propagating or using Cholesky/eig of the 256x256 kernels K_012 and K_67!
# Wait: K_012 is PSD 256x256, K_67 is PSD 256x256! Even simpler: exact double sum via Toeplitz/recurrence or direct matmul!
# Direct matmul: for each t=0..255, form F_t of shape (16, 256) where col s<=t is M^{t-s} b (for one vector b):
# Wait: for a 16x16 system, exact E[h_t h_t^T] for all t=0..255 takes < 0.05s via eigen-decomposition of K_012 (or direct sum)!
# Let's do exact eigen-decomposition of K_012 and K_67? No, direct matrix computation is EVEN faster and exact!
# Specifically, for a scalar kernel K (256x256) and input matrix B_g (16 x m):
# Let S_t = sum_{s=0}^t M^{t-s} B_g e_s^T (shape 16 x m*256), actually for each scalar input column b (16,):
# Define G (256, 16, 256)? No: compute X[t, s] = sum_{u=0}^t M^{t-u} b K[u, s] via recurrence:
# X[0, :] = b[:, None] * K[0, :][None, :]
# X[t, :] = M @ X[t-1, :] + b[:, None] * K[t, :][None, :]
# Then E[h_t h_t^T] = sum_{s=0}^t X[t, s] (M^{t-s} b)^T !!
# WAIT A SECOND! Even simpler: define C_h(t, s) = E[h_t x_s^T] and Sigma_h(t) = E[h_t h_t^T]!
# h_t = M h_{t-1} + B x_t =>
#   Sigma_h(t) = M Sigma_h(t-1) M^T + M E[h_{t-1} x_t^T] B^T + B E[x_t h_{t-1}^T] M^T + B R_x(t, t) B^T!
# And E[h_{t-1} x_t^T] = sum_{u=0}^{t-1} M^{t-1-u} B R_x(u, t) !!
# That's O(T^2 * 16^2) = 0.01 seconds and 100% EXACT to 1e-16!!

def exact_lti_cov(M, Bm, d, T_len=256):
    n = M.shape[0]
    # Precompute powers of M: M_pow[k] = M^k
    M_pow = np.zeros((T_len, n, n))
    M_pow[0] = np.eye(n)
    for k in range(1, T_len):
        M_pow[k] = M_pow[k-1] @ M

    # Build 8x8 correlation blocks R_x(u, t) on the fly? Precompute R_x(u, t) for u <= t?
    # Wait: channels 0,1,2 are diagonal with var_012 * p_same_012[u,t]
    # channels 3,4,5 are diagonal with var_345 * (u==t)
    # channels 6,7 are 2x2 [[1, 1/4], [1/4, 3/4]] * Ea2_67 * p_same_67[u,t]
    R67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])
    B012 = Bm[:, 0:3]
    B345 = Bm[:, 3:6]
    B67  = Bm[:, 6:8]

    Sigma_all = np.zeros((n, n))
    Sigma_q4  = np.zeros((n, n))
    mu_all_outer = np.zeros((n, n))
    mu_q4_outer  = np.zeros((n, n))

    # Maintain running cov_t = E[(h_t - mu_t)(h_t - mu_t)^T] and mu_t
    cov_t = np.zeros((n, n))
    mu_t = np.zeros(n)

    # Precompute M^k B012 and M^k B67
    MB012 = np.einsum('kij,jm->kim', M_pow, B012)  # (T, n, 3)
    MB67  = np.einsum('kij,jm->kim', M_pow, B67)   # (T, n, 2)

    for t in range(T_len):
        # Cross term: E[h_{t-1} x_t^T] B^T = sum_{u=0}^{t-1} M^{t-1-u} B R_x(u, t) B^T
        cross = np.zeros((n, n))
        if t > 0:
            # 0,1,2: sum_{u=max(0, t-47)}^{t-1} p_same_012[u, t] * var_012 * (M^{t-1-u} B012) @ B012^T
            u0 = max(0, t - 47)
            w012 = p_same_012[u0:t, t] * var_012  # length t - u0
            lags = t - 1 - np.arange(u0, t)
            S012 = np.tensordot(w012, MB012[lags], axes=(0, 0))  # (n, 3)
            cross += S012 @ B012.T
            # 6,7: lags 0, 1 (u = t-1, t-2)
            u6 = max(0, t - 2)
            w67 = p_same_67[u6:t, t]
            lags6 = t - 1 - np.arange(u6, t)
            S67 = np.tensordot(w67, MB67[lags6], axes=(0, 0))  # (n, 2)
            cross += S67 @ R67 @ B67.T

        # R_x(t, t) contribution
        B_Rtt_BT = (var_012 * (B012 @ B012.T)
                    + var_345 * (B345 @ B345.T)
                    + p_same_67[t, t] * (B67 @ R67 @ B67.T))

        M_cross = M @ cross
        cov_t = M @ cov_t @ M.T + M_cross + M_cross.T + B_Rtt_BT
        mu_t = M @ mu_t + d

        second_mom = cov_t + np.outer(mu_t, mu_t)
        Sigma_all += second_mom / T_len
        mu_all_outer += np.outer(mu_t, mu_t) / T_len
        if t >= 192:
            Sigma_q4 += second_mom / 64.0
            mu_q4_outer += np.outer(mu_t, mu_t) / 64.0

    return Sigma_all, Sigma_q4, mu_all_outer, mu_q4_outer

P_exact_all, P_exact_q4, mu_all, mu_q4 = exact_lti_cov(M16, B16, d16, 256)
print("\n=== Exact input-law state covariance P_exact_all of 16-dim L core ===")
ev_ex = np.sort(np.linalg.eigvalsh(P_exact_all))[::-1]
print("  sqrt(eig(P_exact_all)):", [f"{np.sqrt(max(0,v)):.4e}" for v in ev_ex])
print("  Exact V_A rms (L part):", np.sqrt(np.trace(C_A_V @ P_exact_all @ C_A_V.T)))
print("  Exact V_B rms (L part):", np.sqrt(np.trace(C_B_V @ P_exact_all @ C_B_V.T)))
print("  Exact S_A gates rms:   ", np.sqrt(np.trace(C_A_S @ P_exact_all @ C_A_S.T)))
print("  Exact S_B gates rms:   ", np.sqrt(np.trace(C_B_S @ P_exact_all @ C_B_S.T)))

# Compare standard balanced truncation (BT) and singular perturbation approx (SPA) of 16-dim L core to r=15,14,13,12
# Using BOTH white-noise Gramian P16 and exact input-law Gramian P_exact_all!
# First define a weighted C_joint: try equal weighting AND sensitivity-balanced weighting!
C_joint_eq = np.vstack([C_A_V, C_A_S, C_B_V, C_B_S])

def balanced_reduction(M, Bm, d, C_out, P_gram, Q_gram, r, mode='bt'):
    # Square-root balancing from P_gram and Q_gram (both SPD)
    Lp = linalg.cholesky(P_gram, lower=True)
    Lq = linalg.cholesky(Q_gram, lower=True)
    U, s, Vt = linalg.svd(Lq.T @ Lp)
    # Balancing transform: T_bal = diag(s^{-1/2}) @ U.T @ Lq.T, T_inv = Lp @ Vt.T @ diag(s^{-1/2})
    sinv2 = 1.0 / np.sqrt(s)
    T_bal = (sinv2[:, None]) * (U.T @ Lq.T)
    T_inv = Lp @ Vt.T * (sinv2[None, :])
    Mb = T_bal @ M @ T_inv
    Bb = T_bal @ Bm
    db = T_bal @ d
    Cb = C_out @ T_inv

    M11, M12 = Mb[:r, :r], Mb[:r, r:]
    M21, M22 = Mb[r:, :r], Mb[r:, r:]
    B1, B2 = Bb[:r], Bb[r:]
    d1, d2 = db[:r], db[r:]
    C1, C2 = Cb[:, :r], Cb[:, r:]

    if mode == 'bt':
        return M11, B1, d1, C1, np.zeros((C_out.shape[0], Bm.shape[1])), np.zeros(C_out.shape[0]), s
    elif mode == 'spa':
        # Singular perturbation approximation: h2 = (I - M22)^{-1} (M21 h1 + B2 x + d2)
        # Note: GRU has NO direct feedthrough D x_t into h_S or y_t except we CAN absorb D into W_i[S] and c (wait: V has NO direct feedthrough D x_t, only c! So for V, D must be 0, while d2 offset CAN be absorbed into c and b_S!)
        I2_M22_inv = np.linalg.inv(np.eye(Mb.shape[0] - r) - M22)
        Mr = M11 + M12 @ I2_M22_inv @ M21
        Br = B1 + M12 @ I2_M22_inv @ B2
        dr = d1 + M12 @ I2_M22_inv @ d2
        Cr = C1 + C2 @ I2_M22_inv @ M21
        Dr = C2 @ I2_M22_inv @ B2
        c0 = C2 @ I2_M22_inv @ d2
        return Mr, Br, dr, Cr, Dr, c0, s

def eval_exact_error(Mr, Br, dr, Cr, c0_V_A=None, c0_V_B=None, Dr_S_A=None, Dr_S_B=None, c0_S_A=None, c0_S_B=None):
    # Form joint error LTI system of dimension 16 + r:
    # h_aug = [h_16; h_r], M_aug = blkdiag(M16, Mr), B_aug = [B16; Br], d_aug = [d16; dr]
    r = Mr.shape[0]
    M_aug = linalg.block_diag(M16, Mr)
    B_aug = np.vstack([B16, Br])
    d_aug = np.concatenate([d16, dr])
    P_all, P_q4, _, _ = exact_lti_cov(M_aug, B_aug, d_aug, 256)
    # Split Cr back into V_A (4), S_A (48), V_B (4), S_B (42)
    i0, i1, i2, i3, i4 = 0, 4, 52, 56, 98
    res = {}
    for nm, C_orig, sl in [('V_A', C_A_V, slice(i0,i1)), ('S_A', C_A_S, slice(i1,i2)),
                           ('V_B', C_B_V, slice(i2,i3)), ('S_B', C_B_S, slice(i3,i4))]:
        C_err = np.hstack([C_orig, -Cr[sl]])
        err_all = np.sqrt(max(0.0, np.trace(C_err @ P_all @ C_err.T)))
        ref_all = np.sqrt(max(0.0, np.trace(C_orig @ P_all[:16, :16] @ C_orig.T)))
        err_q4  = np.sqrt(max(0.0, np.trace(C_err @ P_q4 @ C_err.T)))
        ref_q4  = np.sqrt(max(0.0, np.trace(C_orig @ P_q4[:16, :16] @ C_orig.T)))
        res[nm] = (err_all / ref_all, err_q4 / ref_q4, err_all)
    return res

P_white = linalg.solve_discrete_lyapunov(M16, B16 @ B16.T)
Q_eq = linalg.solve_discrete_lyapunov(M16.T, C_joint_eq.T @ C_joint_eq)

# Also construct a weighted Q that balances V_A, V_B, S_A, S_B!
# Weight each block inversely by its exact RMS norm so all 4 have comparable weight, with extra weight on V_A, V_B
w_VA = 1.0 / np.sqrt(np.trace(C_A_V @ P_exact_all @ C_A_V.T))
w_VB = 1.0 / np.sqrt(np.trace(C_B_V @ P_exact_all @ C_B_V.T))
w_SA = 1.0 / np.sqrt(np.trace(C_A_S @ P_exact_all @ C_A_S.T))
w_SB = 1.0 / np.sqrt(np.trace(C_B_S @ P_exact_all @ C_B_S.T))
C_joint_bal = np.vstack([w_VA * C_A_V, w_SA * C_A_S, w_VB * C_B_V, w_SB * C_B_S])
Q_bal = linalg.solve_discrete_lyapunov(M16.T, C_joint_bal.T @ C_joint_bal)

print("\n=== Exact analytical relative RMS errors of LTI reduction (no D feedthrough, pure BT) ===")
for gname, Pg, Qg in [('White-P + Eq-Q', P_white, Q_eq),
                      ('Exact-P + Eq-Q', P_exact_all, Q_eq),
                      ('Exact-P + Bal-Q', P_exact_all, Q_bal)]:
    print(f"\n  Method: {gname}")
    for r in [15, 14, 13, 12]:
        Mr, Br, dr, Cr, _, _, svs = balanced_reduction(M16, B16, d16, C_joint_eq, Pg, Qg, r, mode='bt')
        res = eval_exact_error(Mr, Br, dr, Cr)
        print(f"    r={r:2d}: V_A={res['V_A'][0]:.5f} (q4:{res['V_A'][1]:.5f}) | "
              f"S_A={res['S_A'][0]:.5f} (q4:{res['S_A'][1]:.5f}) | "
              f"V_B={res['V_B'][0]:.5f} (q4:{res['V_B'][1]:.5f}) | "
              f"S_B={res['S_B'][0]:.5f} (q4:{res['S_B'][1]:.5f}) | max|eig(Mr)|={np.max(np.abs(np.linalg.eigvals(Mr))):.5f}")
