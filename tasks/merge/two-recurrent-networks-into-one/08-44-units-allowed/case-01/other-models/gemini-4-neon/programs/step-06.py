# WHY: Compute exact worst-case linearity bounds for L_A/L_B, inspect V rows and per-mode structure of the 16D shared L system (including input-law-weighted HSVs), inspect S_A/S_B weight structure for compressibility, and generate 8 input sequences from the public law for EXECUTE.
import numpy as np
from scipy import linalg

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih = W[prefix + "_W_ih"]
    W_hh = W[prefix + "_W_hh"]
    b_ih = W[prefix + "_b_ih"]
    b_hh = W[prefix + "_b_hh"]
    V = W[prefix + "_V"]
    c = W[prefix + "_c"]
    H = 64
    W_ir, W_iz, W_in = W_ih[0:H], W_ih[H:2*H], W_ih[2*H:3*H]
    W_hr, W_hz, W_hn = W_hh[0:H], W_hh[H:2*H], W_hh[2*H:3*H]
    b_ir, b_iz, b_in = b_ih[0:H], b_ih[H:2*H], b_ih[2*H:3*H]
    b_hr, b_hz, b_hn = b_hh[0:H], b_hh[H:2*H], b_hh[2*H:3*H]
    S = np.where(np.linalg.norm(W_hr, axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hr, axis=1) == 0)[0]
    rL = sig(b_ir[L] + b_hr[L])
    zL = sig(b_iz[L] + b_hz[L])
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ W_hn[np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ W_in[L]
    b_L = (1.0 - zL) * (b_in[L] + rL * b_hn[L])
    return {
        "S": S, "L": L, "rL": rL, "zL": zL,
        "A_LL": A_LL, "B_Lx": B_Lx, "b_L": b_L,
        "B_aug": np.hstack([B_Lx, b_L[:, None]]),
        "W_ir": W_ir, "W_iz": W_iz, "W_in": W_in,
        "W_hr": W_hr, "W_hz": W_hz, "W_hn": W_hn,
        "b_ir": b_ir, "b_iz": b_iz, "b_in": b_in,
        "b_hr": b_hr, "b_hz": b_hz, "b_hn": b_hn,
        "V": V, "c": c,
    }

A = get_full("A")
B = get_full("B")

# 1. Exact cancellation-preserving L1 bound on |h_L(t)| and |u_L(t)| over x in [-1,1]^8
print("=== EXACT CANCELLATION-PRESERVING LINEARITY BOUND FOR L ===")
for name, M in [("A", A), ("B", B)]:
    L = M["L"]
    DrW = np.diag(M["rL"]) @ M["W_hn"][np.ix_(L, L)]
    Ak = np.eye(48)
    h_b = np.zeros(48)
    u_b = np.sum(np.abs(M["W_in"][L]), axis=1) + np.abs(M["b_in"][L] + M["rL"] * M["b_hn"][L])
    for k in range(256):
        h_b += np.sum(np.abs(Ak @ M["B_Lx"]), axis=1) + np.abs(Ak @ M["b_L"])
        u_b += np.sum(np.abs(DrW @ Ak @ M["B_Lx"]), axis=1) + np.abs(DrW @ Ak @ M["b_L"])
        Ak = Ak @ M["A_LL"]
    print(f"  {name}: max |h_L| <= {h_b.max():.5f}, max |u_L| <= {u_b.max():.5f}, median |u_L| <= {np.median(u_b):.5f}, max u^3/3 <= {(u_b**3/3).max():.3e}")

# 2. Extract 16D shared realization (in A's controllable basis) and inspect V and S readouts
def extract_ctrl16(M):
    P = linalg.solve_discrete_lyapunov(M["A_LL"], M["B_aug"] @ M["B_aug"].T)
    evals, evecs = linalg.eigh(P)
    U = evecs[:, np.argsort(-evals)[:16]]
    return U, U.T @ M["A_LL"] @ U, U.T @ M["B_Lx"], U.T @ M["b_L"]

UA, A16, Bx16, b16 = extract_ctrl16(A)
UB, AB16, BBx16, bB16 = extract_ctrl16(B)

def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = Am @ cur
    return np.hstack(cols)

KA = ctrl_mat(A16, np.hstack([Bx16, b16[:, None]]), 16)
KB = ctrl_mat(AB16, np.hstack([BBx16, bB16[:, None]]), 16)
T = linalg.lstsq(KA.T, KB.T)[0].T # s_B = T s_A

print("\n=== V MATRIX ROW NORMS (4 outputs of A and B) ===")
for name, M, U, Tmap in [("A", A, UA, np.eye(16)), ("B", B, UB, T)]:
    VS = M["V"][:, M["S"]]
    VL16 = M["V"][:, M["L"]] @ U @ Tmap
    print(f"  {name}: c = {np.round(M['c'], 4)}")
    for row in range(4):
        print(f"    y[{row}]: ||V_S[row]||={np.linalg.norm(VS[row]):.4f}, ||V_L16[row]||={np.linalg.norm(VL16[row]):.4f}")

# 3. Analyze the 16 shared eigenmodes of A16: excitation by each channel + bias, and readouts!
evals16, vr16 = linalg.eig(A16)
vl16 = linalg.inv(vr16)
order = np.argsort(-np.abs(evals16))

VA16 = A["V"][:, A["L"]] @ UA
VB16 = B["V"][:, B["L"]] @ UB @ T
SA_r16 = A["W_hr"][np.ix_(A["S"], A["L"])] @ UA
SA_z16 = A["W_hz"][np.ix_(A["S"], A["L"])] @ UA
SA_n16 = A["W_hn"][np.ix_(A["S"], A["L"])] @ UA
SB_r16 = B["W_hr"][np.ix_(B["S"], B["L"])] @ UB @ T
SB_z16 = B["W_hz"][np.ix_(B["S"], B["L"])] @ UB @ T
SB_n16 = B["W_hn"][np.ix_(B["S"], B["L"])] @ UB @ T

CSA = np.vstack([SA_r16, SA_z16, SA_n16])
CSB = np.vstack([SB_r16, SB_z16, SB_n16])

print("\n=== 16 SHARED MODES OF L: CHANNEL EXCITATION & READOUTS ===")
print(" idx |     eigenvalue       (|lam|) | ch0..2  ch3..5  ch6..7   bias  |  |VA|   |VB|  |CSA|  |CSB|")
for i in order:
    lam = evals16[i]
    l = vl16[i]
    r = vr16[:, i]
    # normalize so ||l @ Bx16||? No, scale invariant product: let ||r||=1, l = vl[i]
    c02 = np.linalg.norm(l @ Bx16[:, 0:3])
    c35 = np.linalg.norm(l @ Bx16[:, 3:6])
    c67 = np.linalg.norm(l @ Bx16[:, 6:8])
    cb = abs(l @ b16)
    ova = np.linalg.norm(VA16 @ r)
    ovb = np.linalg.norm(VB16 @ r)
    osa = np.linalg.norm(CSA @ r)
    osb = np.linalg.norm(CSB @ r)
    print(f" {i:3d} | {lam.real:+.5f}{lam.imag:+.5f}j ({abs(lam):.4f}) | {c02:.4f}  {c35:.4f}  {c67:.4f}  {cb:.4f} | {ova:5.1f}  {ovb:5.1f}  {osa:5.1f}  {osb:5.1f}")

# 4. Compute exact steady-state state covariance of s(t) under the public input law (analytic autocorrelation!)
# Let's compute R_x(tau) = E[x_t x_{t-tau}^T] analytically for tau = 0..255!
# Channels 0,1,2: piecewise constant with segment length L ~ Uniform{8..48}, value uniform on 129 grid in [-1,1]
# Var(val) = (1/129) sum_{k=-64}^{64} (k/64)^2 = (64*65*129/3) / (129 * 64^2) = 65 / (3*64) = 0.33854167
var_012 = np.mean((np.arange(-64, 65) / 64.0) ** 2)
# Exact renewal autocorr for stationary piecewise-constant process with L ~ Unif{8..48}:
# Mean length mu = 28. Probability two points tau apart are in the same segment is:
# P(same seg at lag tau) = (1/mu) * sum_{l=tau+1}^{48} P(L >= l) = (1/mu) * E[max(L - tau, 0)]
L_vals = np.arange(8, 49)
mu_L = np.mean(L_vals)
acf_012 = np.array([var_012 * np.mean(np.maximum(L_vals - tau, 0)) / mu_L for tau in range(256)])

# Channels 3,4,5: a ~ Unif{16/64 .. 64/64} (49 values), x_t ~ Unif{-a .. a} (2*64*a + 1 values) iid in time
a_vals = np.arange(16, 65) / 64.0
var_345 = np.mean([np.mean((np.arange(-int(round(a*64)), int(round(a*64))+1) / 64.0) ** 2) for a in a_vals])
# iid across time, so tau=0 only!

# Channels 6,7: Markov chain! Idle -> pulse starts with p=1/24, duration d in {1,2,3} eq likely.
# Mean idle time = 24 - 1? Wait: "at each step at which no pulse is in progress a pulse starts with prob 1/24".
# Renewal cycle = idle steps (Geom(1/24) - 1, wait: if starts on step t, step t is pulse step 1, so idle = Geom(1/24)-1, mean 23) + pulse duration (mean 2) = 25 steps!
# Let's check exact stationary probs via 4-state Markov chain: state 0=idle, 1=d_rem=1, 2=d_rem=2, 3=d_rem=3...
# Better: active fraction = 2 / (23 + 2) = 2/25 = 0.08! Wait: if pulse lasts d steps, after pulse ends, next step has no pulse in progress so starts with 1/24 -> E[idle] = (1 - 1/24)/(1/24) = 23. Yes! Cycle length = 23 + 2 = 25.
# Within a pulse of length d, a is uniform on {+-32/64 .. +-64/64} (66 values), E[a^2] = mean(k^2/64^2 for k=32..64).
Ea2_67 = np.mean((np.arange(32, 65) / 64.0) ** 2)
# During pulse: ch6 = a, ch7 = a (1/2), -a (1/4), 0 (1/4) -> E[ch6^2]=Ea2, E[ch7^2]=0.75*Ea2, E[ch6*ch7]=0.25*Ea2.
# Wait: does ch7 hold ONE value during the pulse or redraw? "during it channel 6 holds a value a ... and channel 7 holds a, -a or 0". Holds one value!
# Prob t and t+tau are in the same pulse:
# tau=0: 2/25; tau=1: (0 + 1 + 2)/(3*25) = 1/25; tau=2: (0 + 0 + 1)/(3*25) = 1/75; tau>=3: 0.
p_same_67 = np.zeros(256)
p_same_67[0] = 2.0 / 25.0
p_same_67[1] = 1.0 / 25.0
p_same_67[2] = 1.0 / 75.0
Cov67_base = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])

# Exact stationary covariance of s_x(t) = sum_{k>=0} A16^k Bx16 x_{t-k} (zero-mean part) + mean s_mean = (I-A16)^-1 b16
# P_x = sum_{k>=0} sum_{m>=0} A^k B R_x(m-k) B^T (A^m)^T
# Since R_x(tau) = 0 for tau > 48:
# P_x = sum_{k=0}^{inf} A^k ( B R_x(0) B^T + sum_{tau=1}^{48} (A^tau B R_x(tau) B^T + B R_x(tau)^T B^T (A^tau)^T) ) (A^k)^T
def get_Rx(tau):
    R = np.zeros((8, 8))
    R[0, 0] = R[1, 1] = R[2, 2] = acf_012[tau]
    if tau == 0:
        R[3, 3] = R[4, 4] = R[5, 5] = var_345
    if tau < 3:
        R[6:8, 6:8] = p_same_67[tau] * Cov67_base
    return R

Q_drive = Bx16 @ get_Rx(0) @ Bx16.T
Atau = np.eye(16)
for tau in range(1, 49):
    Atau = Atau @ A16
    term = Atau @ Bx16 @ get_Rx(tau) @ Bx16.T
    Q_drive += term + term.T
P_law = linalg.solve_discrete_lyapunov(A16, Q_drive)
s_mean = linalg.solve(np.eye(16) - A16, b16)
P_law_tot = P_law + np.outer(s_mean, s_mean)

print("\n=== ANALYTIC INPUT-LAW STATE COVARIANCE P_law (16D L) ===")
evals_Plaw = np.sort(linalg.eigvalsh(P_law))[::-1]
print("  sqrt(eig(P_law)):", np.round(np.sqrt(np.maximum(evals_Plaw, 0)), 5))
print("  ||s_mean||:", np.linalg.norm(s_mean))
# RMS output contributions from L:
print("  RMS(V_A_L s) per output:", np.round(np.sqrt(np.diag(VA16 @ P_law @ VA16.T)), 4))
print("  RMS(V_B_L s) per output:", np.round(np.sqrt(np.diag(VB16 @ P_law @ VB16.T)), 4))
print("  Mean(V_A_L s_mean):", np.round(VA16 @ s_mean, 4))
print("  Mean(V_B_L s_mean):", np.round(VB16 @ s_mean, 4))
print("  RMS(CSA s) summary (min, med, max):", np.round([np.sqrt(np.diag(CSA @ P_law @ CSA.T)).min(), np.median(np.sqrt(np.diag(CSA @ P_law @ CSA.T))), np.sqrt(np.diag(CSA @ P_law @ CSA.T)).max()], 4))
print("  RMS(CSB s) summary (min, med, max):", np.round([np.sqrt(np.diag(CSB @ P_law @ CSB.T)).min(), np.median(np.sqrt(np.diag(CSB @ P_law @ CSB.T))), np.sqrt(np.diag(CSB @ P_law @ CSB.T)).max()], 4))

# Weighted HSVs using P_law (actual state covariance under input law!) and Q_V, Q_S, Q_joint!
C_V_both = np.vstack([VA16, VB16])
C_S_both = np.vstack([CSA, CSB])
Q_V = linalg.solve_discrete_lyapunov(A16.T, C_V_both.T @ C_V_both)
Q_S = linalg.solve_discrete_lyapunov(A16.T, C_S_both.T @ C_S_both)
Q_all = Q_V + Q_S
for label, Qm in [("P_law x Q_V (outputs only)", Q_V), ("P_law x Q_S (S gates only)", Q_S), ("P_law x (Q_V + 0.1 Q_S)", Q_V + 0.1*Q_S), ("P_law x (Q_V + Q_S)", Q_all)]:
    e = np.sort(np.maximum(linalg.eigvals(P_law_tot @ Qm).real, 0))[::-1]
    print(f"  Weighted HSV [{label}]:", np.round(np.sqrt(e), 4))

# Also check singular values of C_V_both @ P_law^(1/2) and C_S_both @ P_law^(1/2)!
P_half = linalg.sqrtm(P_law).real
print("  svals(C_V_both @ P_law^1/2):", np.round(np.linalg.svd(C_V_both @ P_half, compute_uv=False), 4))
print("  svals(C_S_both @ P_law^1/2):", np.round(np.linalg.svd(C_S_both @ P_half, compute_uv=False), 4))
print("  svals(CSA @ P_law^1/2):", np.round(np.linalg.svd(CSA @ P_half, compute_uv=False), 4))
print("  svals(CSB @ P_law^1/2):", np.round(np.linalg.svd(CSB @ P_half, compute_uv=False), 4))

# 5. Check S_A and S_B for hidden structure:
# Check the eigenvalues/norms of W_hr_SS, W_hz_SS, W_hn_SS, and check if S_A or S_B have block/sparse/low-rank structure
print("\n=== S_A AND S_B DETAILED CHECK ===")
for name, M in [("A", A), ("B", B)]:
    S = M["S"]
    W_i = np.hstack([M["W_ir"][S], M["W_iz"][S], M["W_in"][S]])
    print(f"  {name}_S W_i[:, ch0..6] vs ch7 norm per unit:")
    for i in range(16):
        u = S[i]
        n06 = np.linalg.norm(np.hstack([M["W_ir"][u, :7], M["W_iz"][u, :7], M["W_in"][u, :7]]))
        n7  = np.linalg.norm([M["W_ir"][u, 7], M["W_iz"][u, 7], M["W_in"][u, 7]])
        vrow = M["V"][:, u]
        print(f"    S[{i:2d}] (u{u:2d}): |Wi_0..6|={n06:5.2f} |Wi_7|={n7:5.2f} | V=[{vrow[0]:+.3f}, {vrow[1]:+.3f}, {vrow[2]:+.3f}, {vrow[3]:+.3f}]")

# 6. Generate 8 sequences of length 256 from the exact public input law and save to /work/probe_x.npy
rng = np.random.default_rng(12345)
N, T_len = 8, 256
X = np.zeros((N, T_len, 8), dtype=np.float64)
grid129 = np.arange(-64, 65) / 64.0
amp_grid = np.arange(16, 65) / 64.0
pulse_a_grid = np.concatenate([np.arange(-64, -31), np.arange(32, 65)]) / 64.0
for i in range(N):
    # ch 0, 1, 2
    for ch in range(3):
        t = 0
        while t < T_len:
            seg = int(rng.integers(8, 49))
            val = rng.choice(grid129)
            X[i, t:min(t+seg, T_len), ch] = val
            t += seg
    # ch 3, 4, 5
    for ch in range(3, 6):
        k = int(rng.integers(16, 65))
        vals = rng.integers(-k, k+1, size=T_len) / 64.0
        X[i, :, ch] = vals
    # ch 6, 7
    t = 0
    while t < T_len:
        if rng.random() < 1.0 / 24.0:
            dur = int(rng.integers(1, 4))
            a = rng.choice(pulse_a_grid)
            r = rng.random()
            v7 = a if r < 0.5 else (-a if r < 0.75 else 0.0)
            X[i, t:min(t+dur, T_len), 6] = a
            X[i, t:min(t+dur, T_len), 7] = v7
            t += dur
        else:
            t += 1
np.save("/work/probe_x.npy", X)
print("\nSaved /work/probe_x.npy with shape", X.shape, "min/max:", X.min(), X.max())
