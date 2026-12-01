# WHY: Compute exact analytical LTI error of 15->14 reduction (unweighted and under the exact analytical input-law autocorrelation) and inspect N_A and N_B for any prunable/redundant units or shared structure.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd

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
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

# Controllable 15-dim bases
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

# All readouts in the shared 15-dim coordinates (A15 basis)
CV_A = sA['C_V'] @ UA              # (4, 15)
Cr_A = sA['C_r'] @ UA              # (16, 15)
Cz_A = sA['C_z'] @ UA              # (16, 15)
Cn_A = sA['C_n'] @ UA              # (16, 15)

U_B_in_A = UB @ T_AtoB
CV_B = sB['C_V'] @ U_B_in_A        # (4, 15)
Cr_B = sB['C_r'] @ U_B_in_A        # (14, 15)
Cz_B = sB['C_z'] @ U_B_in_A        # (14, 15)
Cn_B = sB['C_n'] @ U_B_in_A        # (14, 15)

# 1. Analytical input-law covariance and autocorrelation R_x(tau) for stationary process (exact!)
# Channels 0,1,2: renewal process with segment length L ~ Uniform{8..48}, E[L] = 28.
# Value v uniform on {-64/64 .. 64/64} (129 values): E[v]=0, Var(v) = (1/129) * sum_{k=-64}^{64} (k/64)^2
vals_129 = np.arange(-64, 65) / 64.0
var_012 = np.mean(vals_129**2)
# Exact probability that two steps separated by lag tau >= 0 are in the SAME segment (stationary renewal):
# Remaining life distribution: P(R > tau) = (1/E[L]) * sum_{l=tau+1}^{48} P(L >= l)
L_vals = np.arange(8, 49)
E_L = np.mean(L_vals)
p_same_012 = np.zeros(256)
for tau in range(256):
    # P(L >= l) for l = 1..48; stationary prob remaining lifetime > tau is sum_{l=tau+1}^48 P(L >= l) / E[L]
    # Wait: if tau=0, same segment prob = 1. In general, same segment iff remaining life >= tau+1
    # Check: sum_{l=1}^48 P(L >= l) = E[L], so for tau=0, prob = 1.
    p_same_012[tau] = np.sum([np.mean(L_vals >= l) for l in range(tau + 1, 49)]) / E_L

# Channels 3,4,5: a uniform on {16/64 .. 64/64} (49 values). Given a=m/64, x_t iid uniform on {-m/64..m/64}.
# Var(x_t | m) = m*(m+1)/(3*64^2).
m_vals = np.arange(16, 65)
var_345 = np.mean(m_vals * (m_vals + 1) / (3.0 * 64.0**2))

# Channels 6,7: Markov chain!
# States: IDLE (0), PULSE_REM1, PULSE_REM2, PULSE_REM3.
# Actually let's compute exact stationary distribution & autocorrelation of (x6, x7)
# At IDLE, stays IDLE w.p. 23/24; starts pulse w.p. 1/24 with length 1, 2, or 3 equally likely (1/3 each).
# Mean cycle length = 24 (wait: geometric waiting time before pulse has mean 23? No: at each idle step, starts pulse w.p. p=1/24,
# so mean idle run before pulse is (1-p)/p = 23? Wait: if pulse finishes at step t, step t+1 is "no pulse in progress", so starts w.p. 1/24 immediately!
# Thus mean idle steps between pulses = (1 - 1/24) / (1/24) = 23, mean pulse length = 2, total cycle = 25!
# Let's verify via exact 4-state Markov transition matrix:
# State 0: idle (outputs 0,0)
# State 1: pulse with 0 more steps left (last step of pulse) -> goes to state 0? NO! At next step no pulse is in progress, so from state 1 next step starts new pulse w.p. 1/24 or idle w.p. 23/24!
# Wait: let's track "remaining steps AFTER current step":
# Wait: when no pulse is in progress at step t: w.p. 1/24 a pulse starts AT step t, lasting L in {1,2,3} steps (t .. t+L-1).
# So let state at step t be r_rem = remaining steps including step t:
# r_rem = 0 (idle at t)
# r_rem = 1 (pulse at t, ends at t)
# r_rem = 2 (pulse at t, continues at t+1)
# r_rem = 3 (pulse at t, continues at t+1, t+2)
# Transitions from t to t+1:
# From 0 or 1: next step has no pulse in progress -> 0 w.p. 23/24, 1 w.p. 1/72, 2 w.p. 1/72, 3 w.p. 1/72
# From 2: -> 1 w.p. 1
# From 3: -> 2 w.p. 1
P_mc = np.array([
    [23/24, 1/72, 1/72, 1/72],
    [23/24, 1/72, 1/72, 1/72],
    [0.0,   1.0,  0.0,  0.0],
    [0.0,   0.0,  1.0,  0.0],
])
# Stationary distribution pi @ P_mc = pi
evals_mc, evecs_mc = np.linalg.eig(P_mc.T)
pi = np.real(evecs_mc[:, np.argmin(np.abs(evals_mc - 1.0))])
pi /= pi.sum()
# During a pulse, a is uniform on multiples of 1/64 with 1/2 <= |a| <= 1 -> k in {32..64} union {-64..-32}
a_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
Ea2 = np.mean(a_vals**2)
# Channel 6 holds a; Channel 7 holds a (1/2), -a (1/4), 0 (1/4) -> E[x6^2]=Ea2, E[x7^2]=0.75*Ea2, E[x6 x7]=0.25*Ea2
# Same-pulse prob at lag tau:
# tau=0: P(in pulse) = pi[1]+pi[2]+pi[3]
# tau=1: same pulse iff state at t is 2 or 3 -> pi[2]+pi[3]
# tau=2: same pulse iff state at t is 3 -> pi[3]
# tau>=3: 0 (independent pulses have E[a]=0)
p_same_67 = np.zeros(256)
p_same_67[0] = pi[1] + pi[2] + pi[3]
p_same_67[1] = pi[2] + pi[3]
p_same_67[2] = pi[3]
cov_67_pulse = np.array([[Ea2, 0.25*Ea2], [0.25*Ea2, 0.75*Ea2]])

print("=== Exact analytical input-law variances & correlations ===")
print(f"  ch 0,1,2: var={var_012:.5f}, p_same[0..5]={np.round(p_same_012[:6], 4)}")
print(f"  ch 3,4,5: var={var_345:.5f}")
print(f"  ch 6,7:   pi={np.round(pi, 5)}, P(pulse)={p_same_67[0]:.5f}, Ea2={Ea2:.5f}, var6={p_same_67[0]*Ea2:.5f}, var7={p_same_67[0]*0.75*Ea2:.5f}, cov67={p_same_67[0]*0.25*Ea2:.5f}")

# Build exact R_x[tau] (8x8) for tau=0..255
Rx = np.zeros((256, 8, 8))
for tau in range(256):
    for ch in [0, 1, 2]:
        Rx[tau, ch, ch] = var_012 * p_same_012[tau]
    if tau == 0:
        for ch in [3, 4, 5]:
            Rx[tau, ch, ch] = var_345
    Rx[tau, 6:8, 6:8] = p_same_67[tau] * cov_67_pulse

# Compute exact steady-state state covariance Sigma_h of 15-dim LTI system h(t) = sum_{k>=0} A^k B x_{t-k}
# Sigma_h = sum_{k=0}^K sum_{l=0}^K A^k B R_x(|k-l|) B^T (A^T)^l
# Note: since max |eig(A)| = 0.985, 0.985^300 = 0.01, let's compute exact time-averaged covariance over t=1..256 (and t=193..256)!
# Wait: for finite t, h(t) = sum_{k=0}^{t-1} A^k B x_{t-k} + h_d(t)
# Note: for ch 0,1,2, at t=1 a new segment starts, so using stationary R_x is very close (and exact for steady state / F_j).
# Let's compute exact steady-state Sigma_h using M=400 lags:
M_lag = 400
AkB = np.zeros((M_lag, 15, 8))
Ak = np.eye(15)
for k in range(M_lag):
    AkB[k] = Ak @ B15
    Ak = Ak @ A15

# Sigma_x_part = sum_{k,l} AkB[k] Rx[|k-l|] AkB[l]^T (Rx[tau]=0 for tau>=49)
Sigma_h = np.zeros((15, 15))
for k in range(M_lag):
    for l in range(max(0, k - 48), min(M_lag, k + 49)):
        Sigma_h += AkB[k] @ Rx[abs(k - l)] @ AkB[l].T
Sigma_h = 0.5 * (Sigma_h + Sigma_h.T)

# Also mean state h_mean = (I - A15)^{-1} d15
h_mean = np.linalg.solve(np.eye(15) - A15, d15)
Sigma_h_tot = Sigma_h + np.outer(h_mean, h_mean)

print("\n=== Exact RMS magnitudes in 15-dim LTI system under input law ===")
for label, C in [('CV_A (V_A h_L)', CV_A), ('CV_B (V_B h_L)', CV_B),
                 ('Cr_A', Cr_A), ('Cz_A', Cz_A), ('Cn_A', Cn_A),
                 ('Cr_B', Cr_B), ('Cz_B', Cz_B), ('Cn_B', Cn_B)]:
    var_tot = np.trace(C @ Sigma_h @ C.T)
    mean_norm = np.linalg.norm(C @ h_mean)
    rms_per_row = np.sqrt(np.diag(C @ Sigma_h @ C.T))
    print(f"  {label:15s}: sqrt(tr(C Sig C^T))={np.sqrt(var_tot):.4f}, ||C h_mean||={mean_norm:.4f}, "
          f"per-unit rms=[{rms_per_row.min():.3f}, {rms_per_row.max():.3f}]")

# Also check RMS of u_n in L_A and L_B under input law!
for name, s, U_in_A in [('A', sA, UA), ('B', sB, U_B_in_A)]:
    # h_L = U_in_A @ h_15
    # u_n(t) = W_in_L x_t + r_L * W_hn_LL h_L(t-1) + eff_b
    # Approx variance of h_L:
    Sig_L = U_in_A @ Sigma_h @ U_in_A.T
    rms_hL = np.sqrt(np.diag(Sig_L))
    print(f"  L_{name}: RMS |h_L| max={rms_hL.max():.5f}, median={np.median(rms_hL):.5f} (cubic ~(3*rms^3) ~ {3*rms_hL.max()**3:.2e})")

# 2. Evaluate 15 -> 14 (and 13, 12) Balanced Truncation & Singular Perturbation Approximation!
# Stack all readouts C_all, plus also try different weightings of CV vs C_gates!
C_all_A = np.vstack([CV_A, Cr_A, Cz_A, Cn_A])
C_all_B = np.vstack([CV_B, Cr_B, Cz_B, Cn_B])
C_all = np.vstack([C_all_A, C_all_B])

def eval_lti_reduction(A_full, B_full, d_full, C_blocks, A_red, B_red, d_red, C_red_blocks, absorb_dc=True, label=""):
    # Error system: e_C(t) = C_full h_full(t) - C_red h_red(t) (- dc_fix)
    # Build difference LTI system on [h_full; h_red]
    n1, n2 = A_full.shape[0], A_red.shape[0]
    A_err = np.block([[A_full, np.zeros((n1, n2))], [np.zeros((n2, n1)), A_red]])
    B_err = np.vstack([B_full, B_red])
    # Compute Sigma_err under input law Rx
    AkB_e = np.zeros((M_lag, n1 + n2, 8))
    Ak = np.eye(n1 + n2)
    for k in range(M_lag):
        AkB_e[k] = Ak @ B_err
        Ak = Ak @ A_err
    Sig_e = np.zeros((n1 + n2, n1 + n2))
    for k in range(M_lag):
        for l in range(max(0, k - 48), min(M_lag, k + 49)):
            Sig_e += AkB_e[k] @ Rx[abs(k - l)] @ AkB_e[l].T
    Sig_e = 0.5 * (Sig_e + Sig_e.T)

    # Also transient error from d_full / d_red over t=1..256
    h_d_full = np.zeros((256, n1))
    h_d_red = np.zeros((256, n2))
    hf, hr = np.zeros(n1), np.zeros(n2)
    for t in range(256):
        hf = A_full @ hf + d_full
        hr = A_red @ hr + d_red
        h_d_full[t] = hf
        h_d_red[t] = hr
    dc_full = np.linalg.solve(np.eye(n1) - A_full, d_full)
    dc_red = np.linalg.solve(np.eye(n2) - A_red, d_red)

    print(f"\n--- LTI Reduction Evaluation: {label} (r={n2}) ---")
    for name, Cf, Cr in zip(['CV_A', 'CV_B', 'C_N_A', 'C_N_B'], C_blocks, C_red_blocks):
        Ce = np.hstack([Cf, -Cr])
        sig_num = np.trace(Ce @ Sig_e @ Ce.T)
        sig_den = np.trace(Cf @ Sigma_h @ Cf.T)
        rel_x = np.sqrt(sig_num / sig_den)
        # d-error:
        diff_d = h_d_full @ Cf.T - h_d_red @ Cr.T
        if absorb_dc:
            diff_d = diff_d - (Cf @ dc_full - Cr @ dc_red)[None, :]
        rms_d = np.sqrt(np.mean(np.sum(diff_d**2, axis=1)))
        rel_tot = np.sqrt((sig_num + rms_d**2) / sig_den)
        print(f"  {name:6s}: rel_err(x)={rel_x:.5f}, rms_err(d)={rms_d:.5f}, rel_tot={rel_tot:.5f} (abs_rms={np.sqrt(sig_num):.5f})")

def balanced_reduction(A, B, d, C_list, weights, r, method='bt'):
    # Build weighted C
    Cw = np.vstack([w * C for w, C in zip(weights, C_list)])
    B_aug = np.hstack([B, d[:, None]])
    P = solve_discrete_lyapunov(A, B_aug @ B_aug.T)
    Q = solve_discrete_lyapunov(A.T, Cw.T @ Cw)
    P, Q = 0.5*(P+P.T), 0.5*(Q+Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    # Balancing transform: T_bal @ P @ T_bal^T = diag(s), T_bal^{-T} @ Q @ T_bal^{-1} = diag(s)
    # Specifically: T_inv = Rp @ Vt.T @ diag(1/sqrt(s)), T = diag(1/sqrt(s)) @ U.T @ Rq.T
    s_inv_sqrt = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ s_inv_sqrt
    T = s_inv_sqrt @ U.T @ Rq.T
    Ab = T @ A @ T_inv
    Bb = T @ B
    db = T @ d
    Cbs = [C @ T_inv for C in C_list]

    if method == 'bt':
        A_r = Ab[:r, :r]
        B_r = Bb[:r, :]
        d_r = db[:r]
        Cs_r = [Cb[:, :r] for Cb in Cbs]
    elif method == 'spa':
        # Singular perturbation: h2 = (I - A22)^{-1} (A21 h1 + B2 x + d2)
        # Note: cannot add direct feedthrough D x_t to V, so only keep A_r, B_r, d_r, C_r!
        # Wait: A_r = A11 + A12 (I - A22)^{-1} A21, B_r = B1 + A12 (I - A22)^{-1} B2, d_r = d1 + A12 (I - A22)^{-1} d2
        # C_r = C1 + C2 (I - A22)^{-1} A21  (and D_r = C2 (I - A22)^{-1} B2 is dropped if no feedthrough!)
        A11, A12, A21, A22 = Ab[:r, :r], Ab[:r, r:], Ab[r:, :r], Ab[r:, r:]
        B1, B2 = Bb[:r], Bb[r:]
        d1, d2 = db[:r], db[r:]
        inv22 = np.linalg.inv(np.eye(len(s) - r) - A22)
        A_r = A11 + A12 @ inv22 @ A21
        B_r = B1 + A12 @ inv22 @ B2
        d_r = d1 + A12 @ inv22 @ d2
        Cs_r = [Cb[:, :r] + Cb[:, r:] @ inv22 @ A21 for Cb in Cbs]
    return A_r, B_r, d_r, Cs_r, s

C_blocks = [CV_A, CV_B, np.vstack([Cr_A, Cz_A, Cn_A]), np.vstack([Cr_B, Cz_B, Cn_B])]

for r in [14, 13]:
    A_r, B_r, d_r, Cs_r, hsv = balanced_reduction(A15, B15, d15, C_blocks, [1, 1, 1, 1], r, 'bt')
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Unweighted BT r={r}")

    A_r, B_r, d_r, Cs_r, hsv = balanced_reduction(A15, B15, d15, C_blocks, [1, 1, 1, 1], r, 'spa')
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Unweighted SPA(no-D) r={r}")

# Also try Sigma_h-weighted (input-law covariance weighted!) BT: replace P with Sigma_h_tot!
def cov_balanced_bt(A, B, d, C_list, weights, r):
    Cw = np.vstack([w * C for w, C in zip(weights, C_list)])
    P = Sigma_h_tot
    Q = solve_discrete_lyapunov(A.T, Cw.T @ Cw)
    Q = 0.5 * (Q + Q.T)
    ep, Up = np.linalg.eigh(P)
    eq, Uq = np.linalg.eigh(Q)
    Rp = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))
    Rq = Uq @ np.diag(np.sqrt(np.maximum(eq, 0)))
    U, s, Vt = svd(Rq.T @ Rp)
    s_inv_sqrt = np.diag(1.0 / np.sqrt(s))
    T_inv = Rp @ Vt.T @ s_inv_sqrt
    T = s_inv_sqrt @ U.T @ Rq.T
    Ab, Bb, db = T @ A @ T_inv, T @ B, T @ d
    Cbs = [C @ T_inv for C in C_list]
    return Ab[:r, :r], Bb[:r], db[:r], [Cb[:, :r] for Cb in Cbs], s

for r in [14, 13]:
    A_r, B_r, d_r, Cs_r, hsv = cov_balanced_bt(A15, B15, d15, C_blocks, [5.0, 5.0, 1.0, 1.0], r)
    print(f"  Cov-weighted HSVs (w=[5,5,1,1]): {np.round(hsv, 4)}")
    eval_lti_reduction(A15, B15, d15, C_blocks, A_r, B_r, d_r, Cs_r, True, f"Cov-BT w=[5,5,1,1] r={r}")

# 3. Also inspect exact HSVs of CV_A alone and CV_B alone (to see which of the 15 modes matter for outputs!)
print("\n=== HSVs of CV_A, CV_B, C_N_A, C_N_B separately ===")
for name, C in zip(['CV_A', 'CV_B', 'C_N_A', 'C_N_B'], C_blocks):
    _, _, _, _, hsv = cov_balanced_bt(A15, B15, d15, [C], [1.0], 14)
    print(f"  {name:6s} cov-HSVs: {np.round(hsv, 4)}")

# 4. Also check N_A and N_B for any near-singular / unobservable / decoupled structure!
print("\n=== N_A and N_B internal structure check ===")
for name, s in [('A', sA), ('B', sB)]:
    # Linearized Jacobian of N_N around h_N=0? No, check column norms and row norms and V_N!
    V_N = s['V_N']
    print(f"\n{name}: V_N shape={V_N.shape}, sv={np.round(svd(V_N, compute_uv=False), 4)}")
    # Check smallest singular value of W_hz_NN in B!
    for gname in ['W_hr_NN', 'W_hz_NN', 'W_hn_NN']:
        svs = svd(s[gname], compute_uv=False)
        print(f"  {gname} smallest 3 sv: {svs[-3:]}")
    # Check if any unit of N has tiny norm in [V_N; W_hr_NN; W_hz_NN; W_hn_NN]
    out_mat = np.vstack([V_N, s['W_hr_NN'], s['W_hz_NN'], s['W_hn_NN']])
    col_norms = np.linalg.norm(out_mat, axis=0)
    print(f"  Out-col norms sorted: {np.round(np.sort(col_norms), 4)}")
    print(f"  Out-mat sv: {np.round(svd(out_mat, compute_uv=False), 4)}")
