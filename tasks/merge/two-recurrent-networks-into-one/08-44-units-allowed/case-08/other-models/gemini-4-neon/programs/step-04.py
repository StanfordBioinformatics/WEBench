# WHY: Align the 15-dim controllable LTI subspaces of L_A and L_B to verify exact equivalence, bound L_A/L_B pre-activations, inspect N_A and N_B in shared coordinates, and compute LTI truncation errors.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd, schur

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
        'W_in_L': W_in[L], 'W_hn_LL': W_hn[np.ix_(L, L)],
        'b_in_L': b_in[L], 'b_hn_L': b_hn[L],
        'C_V': V[:, L], 'C_r': W_hr[np.ix_(N, L)], 'C_z': W_hz[np.ix_(N, L)], 'C_n': W_hn[np.ix_(N, L)],
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N], 'c': c
    }

sA = extract_all('A')
sB = extract_all('B')

# 1. Extract the 15-dim controllable subspace of L_A and L_B via controllability Gramian P
def get_controllable_basis(s):
    B_aug = np.hstack([s['B'], s['d_L'][:, None]])
    P = solve_discrete_lyapunov(s['A'], B_aug @ B_aug.T)
    P = 0.5 * (P + P.T)
    evals, evecs = np.linalg.eigh(P)
    order = np.argsort(-evals)
    evals, evecs = evals[order], evecs[:, order]
    print(f"  P evals 12..19: {evals[12:19]}")
    U = evecs[:, :15]  # orthonormal basis of controllable subspace (|L| x 15)
    # Verify invariance: (I - U U^T) A U should be 0, (I - U U^T) B_aug should be 0
    inv_err_A = np.linalg.norm((np.eye(len(s['L'])) - U @ U.T) @ s['A'] @ U)
    inv_err_B = np.linalg.norm((np.eye(len(s['L'])) - U @ U.T) @ B_aug)
    print(f"  Invariance err A={inv_err_A:.3e}, B_aug={inv_err_B:.3e}")
    A15 = U.T @ s['A'] @ U
    B15 = U.T @ s['B']
    d15 = U.T @ s['d_L']
    return U, A15, B15, d15

print("=== Controllable subspaces ===")
UA, AA15, BA15, dA15 = get_controllable_basis(sA)
UB, AB15, BB15, dB15 = get_controllable_basis(sB)

# Find exact similarity transform T such that h_B15 = T @ h_A15 (for all inputs!)
# Using Krylov matrices K_A = [B_A, A_A B_A, ..., A_A^14 B_A], K_B = [B_B, A_B B_B, ...]
def krylov(A, B, steps=20):
    cols = []
    cur = B.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = A @ cur
    return np.hstack(cols)

KA = krylov(AA15, np.hstack([BA15, dA15[:, None]]), 20)
KB = krylov(AB15, np.hstack([BB15, dB15[:, None]]), 20)
# Solve T @ KA = KB => T = KB @ pinv(KA)
T_AtoB = KB @ np.linalg.pinv(KA)
print("\n=== Exact similarity T (h_B15 = T @ h_A15) ===")
print("  ||T A_A15 - A_B15 T||:", np.linalg.norm(T_AtoB @ AA15 - AB15 @ T_AtoB))
print("  ||T B_A15 - B_B15||:  ", np.linalg.norm(T_AtoB @ BA15 - BB15))
print("  ||T d_A15 - d_B15||:  ", np.linalg.norm(T_AtoB @ dA15 - dB15))
print("  cond(T):", np.linalg.cond(T_AtoB), "sv(T):", np.round(svd(T_AtoB, compute_uv=False), 4))

# 2. Bound max |u_n(t)| for every unit in L_A and L_B over |x_t| <= 1 (exact L1 impulse response bound!)
print("\n=== Exact worst-case |u_n| bound in L_A and L_B over |x_t|<=1 ===")
for name, s in [('A', sA), ('B', sB)]:
    # h_L(t) = sum_{k=0}^{t-1} A^k (B x_{t-k} + d)
    # u_n(t) = W_in x_t + r_L * (W_hn h_L(t-1) + b_hn) + b_in
    #        = W_in x_t + (b_in + r_L b_hn) + diag(r_L) W_hn sum_{k=0}^{t-2} A^k (B x_{t-1-k} + d)
    # Worst-case |u_n| for T=256:
    # sum_k |M_k| @ 1 + |bias_total|
    nL = len(s['L'])
    M_h = np.diag(s['r_L']) @ s['W_hn_LL']
    eff_b = s['b_in_L'] + s['r_L'] * s['b_hn_L']
    abs_sum_x = np.sum(np.abs(s['W_in_L']), axis=1)
    bias_sum = eff_b.copy()
    Ak = np.eye(nL)
    h_abs_sum_x = np.zeros(nL)
    h_bias_sum = np.zeros(nL)
    for k in range(256):
        AkB = Ak @ s['B']
        Akd = Ak @ s['d_L']
        h_abs_sum_x += np.sum(np.abs(AkB), axis=1)
        h_bias_sum += Akd
        if k < 255:
            abs_sum_x += np.sum(np.abs(M_h @ AkB), axis=1)
            bias_sum += M_h @ Akd
        Ak = Ak @ s['A']
    u_bound = abs_sum_x + np.abs(bias_sum)
    h_bound = h_abs_sum_x + np.abs(h_bias_sum)
    print(f"  {name}: max worst-case |u_n| = {u_bound.max():.5f}, median = {np.median(u_bound):.5f}, "
          f"max |u_n|^3/3 = {(u_bound.max()**3)/3:.3e}")
    print(f"  {name}: max worst-case |h_L| = {h_bound.max():.5f}, median = {np.median(h_bound):.5f}")

# 3. Inspect N_A and N_B in detail (and in shared L15 coords!)
# Map C_B into A15 coords: C_B_in_A15 = C_B @ UB @ T_AtoB
print("\n=== Detailed inspection of N_A (16) and N_B (14) ===")
for name, s, U_to_shared in [('A', sA, UA), ('B', sB, UB @ T_AtoB)]:
    print(f"\n--- {name} Nonlinear units (|N|={len(s['N'])}) ---")
    Cr15 = s['C_r'] @ U_to_shared
    Cz15 = s['C_z'] @ U_to_shared
    Cn15 = s['C_n'] @ U_to_shared
    CV15 = s['C_V'] @ U_to_shared
    print(f"  ||CV15||={np.linalg.norm(CV15):.4f}, ||V_N||={np.linalg.norm(s['V_N']):.4f}")
    # Inspect each unit of N
    print("  i  u  | ||V_N|| ||W_NN_out|| | ||Wir|| ||Wiz|| ||Win|| | ||Cr15|| ||Cz15|| ||Cn15|| | ||WhrNN|| ||WhzNN|| ||WhnNN|| |   b_r    b_z   b_in   b_hn")
    for i, u in enumerate(s['N']):
        wnn_out = np.sqrt(np.linalg.norm(s['W_hr_NN'][:,i])**2 + np.linalg.norm(s['W_hz_NN'][:,i])**2 + np.linalg.norm(s['W_hn_NN'][:,i])**2)
        print(f"  {i:2d} {u:2d} | {np.linalg.norm(s['V_N'][:,i]):7.3f} {wnn_out:10.3f} | "
              f"{np.linalg.norm(s['W_ir_N'][i]):7.3f} {np.linalg.norm(s['W_iz_N'][i]):7.3f} {np.linalg.norm(s['W_in_N'][i]):7.3f} | "
              f"{np.linalg.norm(Cr15[i]):8.2f} {np.linalg.norm(Cz15[i]):8.2f} {np.linalg.norm(Cn15[i]):8.2f} | "
              f"{np.linalg.norm(s['W_hr_NN'][i]):9.3f} {np.linalg.norm(s['W_hz_NN'][i]):9.3f} {np.linalg.norm(s['W_hn_NN'][i]):9.3f} | "
              f"{s['b_r_N'][i]:+6.2f} {s['b_z_N'][i]:+6.2f} {s['b_in_N'][i]:+6.2f} {s['b_hn_N'][i]:+6.2f}")

    # Check sparsity / structure of W_h*[N, N]
    for gname, M in [('W_hr_NN', s['W_hr_NN']), ('W_hz_NN', s['W_hz_NN']), ('W_hn_NN', s['W_hn_NN'])]:
        print(f"  {gname}: sv={np.round(svd(M, compute_uv=False), 3)}")

# 4. Compare N_A and N_B in shared 15-dim LTI coordinates (with normalized L15 state using P_A15^{1/2})!
B_aug_A = np.hstack([BA15, dA15[:, None]])
P15 = solve_discrete_lyapunov(AA15, B_aug_A @ B_aug_A.T)
P15 = 0.5 * (P15 + P15.T)
ep, Up = np.linalg.eigh(P15)
S15 = Up @ np.diag(np.sqrt(np.maximum(ep, 0)))  # scale so white-input state cov = I

def unit_features_shared(s, U_to_shared):
    # Normalize L-readout by S15 so it's in same scale as x!
    Cr = s['C_r'] @ U_to_shared @ S15
    Cz = s['C_z'] @ U_to_shared @ S15
    Cn = s['C_n'] @ U_to_shared @ S15
    # Stack (r, z) features which are invariant to sign of h_N
    Frz = np.hstack([s['W_ir_N'], Cr, s['b_r_N'][:,None], s['W_iz_N'], Cz, s['b_z_N'][:,None]])
    Fn = np.hstack([s['W_in_N'], Cn, s['b_in_N'][:,None], s['b_hn_N'][:,None]])
    return Frz, Fn

FrzA, FnA = unit_features_shared(sA, UA)
FrzB, FnB = unit_features_shared(sB, UB @ T_AtoB)

# Cosine similarity matrix on Frz and |Fn|
nFrzA = FrzA / np.linalg.norm(FrzA, axis=1, keepdims=True)
nFrzB = FrzB / np.linalg.norm(FrzB, axis=1, keepdims=True)
nFnA = FnA / np.linalg.norm(FnA, axis=1, keepdims=True)
nFnB = FnB / np.linalg.norm(FnB, axis=1, keepdims=True)
sim_rz = nFrzA @ nFrzB.T
sim_n = np.abs(nFnA @ nFnB.T)
print("\n=== N_A vs N_B similarity in SHARED L15 coordinates ===")
print(f"  max sim_rz = {sim_rz.max():.4f}, max sim_n = {sim_n.max():.4f}, max (sim_rz+sim_n)/2 = {((sim_rz+sim_n)/2).max():.4f}")
comb = (sim_rz + sim_n) / 2
for fi in np.argsort(-comb.ravel())[:12]:
    i, j = divmod(fi, comb.shape[1])
    print(f"  N_A[{i:2d}](u={sA['N'][i]:2d}) vs N_B[{j:2d}](u={sB['N'][j]:2d}): sim_rz={sim_rz[i,j]:+.4f}, sim_n={sim_n[i,j]:.4f}")

# Also check WITHIN N_A and WITHIN N_B for duplicate/correlated units!
simA_rz = nFrzA @ nFrzA.T - np.eye(len(sA['N'])) * 2
simA_n = np.abs(nFnA @ nFnA.T) - np.eye(len(sA['N'])) * 2
simB_rz = nFrzB @ nFrzB.T - np.eye(len(sB['N'])) * 2
simB_n = np.abs(nFnB @ nFnB.T) - np.eye(len(sB['N'])) * 2
print(f"  Within N_A max (sim_rz+sim_n)/2 = {((simA_rz+simA_n)/2).max():.4f}")
print(f"  Within N_B max (sim_rz+sim_n)/2 = {((simB_rz+simB_n)/2).max():.4f}")
