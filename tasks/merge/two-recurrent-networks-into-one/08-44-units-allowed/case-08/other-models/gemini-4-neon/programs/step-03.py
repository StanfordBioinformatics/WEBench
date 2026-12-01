# WHY: Analyze exact shared eigenvalues, controllability/observability Gramians, and Hankel singular values of the LTI blocks L_A, L_B, and their joint system, and check for shared/redundant structure in N_A and N_B.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd

def extract_lti(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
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
    B_mat = np.diag(1 - z_L) @ W_in[L]  # (|L|, 8)
    C_V = V[:, L]
    C_r = W_hr[np.ix_(N, L)]
    C_z = W_hz[np.ix_(N, L)]
    C_n = W_hn[np.ix_(N, L)]
    C_mat = np.vstack([C_V, C_r, C_z, C_n])

    return {
        'L': L, 'N': N, 'r_L': r_L, 'z_L': z_L, 'd_L': d_L,
        'A': A_mat, 'B': B_mat, 'C': C_mat,
        'C_V': C_V, 'C_r': C_r, 'C_z': C_z, 'C_n': C_n,
        'W_ir_N': W_ir[N], 'W_iz_N': W_iz[N], 'W_in_N': W_in[N],
        'W_hr_NN': W_hr[np.ix_(N, N)], 'W_hz_NN': W_hz[np.ix_(N, N)], 'W_hn_NN': W_hn[np.ix_(N, N)],
        'b_r_N': b_ir[N] + b_hr[N], 'b_z_N': b_iz[N] + b_hz[N], 'b_in_N': b_in[N], 'b_hn_N': b_hn[N],
        'V_N': V[:, N]
    }

sA = extract_lti('A')
sB = extract_lti('B')

# 1. Exact eigenvalue matching between A_A and A_B
evA = np.linalg.eigvals(sA['A'])
evB = np.linalg.eigvals(sB['A'])
print("=== Eigenvalue matching between A_LL(A) and A_LL(B) ===")
usedB = set()
matches = []
for i, ea in enumerate(evA):
    dists = np.abs(evB - ea)
    j = np.argmin(dists)
    if dists[j] < 1e-4:
        matches.append((ea, evB[j], dists[j]))
        usedB.add(j)
print(f"Matched eigenvalues (<1e-4): {len(matches)}")
for ea, eb, d in sorted(matches, key=lambda x: -abs(x[0])):
    print(f"  {ea.real:+.6f}{ea.imag:+.6f}j  (diff={d:.2e}, |ev|={abs(ea):.6f})")

unmatchedA = [ea for ea in evA if np.min(np.abs(evB - ea)) >= 1e-4]
unmatchedB = [eb for eb in evB if np.min(np.abs(evA - eb)) >= 1e-4]
print(f"Unmatched in A: {len(unmatchedA)}, max |ev|={max(abs(e) for e in unmatchedA):.5f}")
print(f"Unmatched in B: {len(unmatchedB)}, max |ev|={max(abs(e) for e in unmatchedB):.5f}")

# 2. Compute Hankel singular values for A, B, and Joint!
def hankel_sv(A, B, C, label):
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    # Symmetrize
    P = 0.5 * (P + P.T)
    Q = 0.5 * (Q + Q.T)
    # Check eigenvalues of P, Q
    ep = np.linalg.eigvalsh(P)
    eq = np.linalg.eigvalsh(Q)
    # Use eigendecomposition for numerical stability if PSD
    ep_pos = np.maximum(ep, 0)
    eq_pos = np.maximum(eq, 0)
    Up = np.linalg.eigh(P)[1]
    Uq = np.linalg.eigh(Q)[1]
    Rp = Up @ np.diag(np.sqrt(ep_pos))  # P = Rp @ Rp.T
    Rq = Uq @ np.diag(np.sqrt(eq_pos))  # Q = Rq @ Rq.T
    hsv = svd(Rq.T @ Rp, compute_uv=False)
    print(f"\n=== Hankel SVs: {label} (dim={A.shape[0]}) ===")
    print(f"  min eig(P)={ep.min():.3e}, min eig(Q)={eq.min():.3e}")
    print(f"  HSV[0:20]:  {np.round(hsv[:20], 5)}")
    print(f"  HSV[20:40]: {np.round(hsv[20:40], 5)}")
    if len(hsv) > 40:
        print(f"  HSV[40:60]: {np.round(hsv[40:60], 5)}")
    return P, Q, hsv

# Without d_L
hankel_sv(sA['A'], sA['B'], sA['C'], "A_L (B only)")
hankel_sv(sB['A'], sB['B'], sB['C'], "B_L (B only)")

# With d_L appended as 9th input
BA_aug = np.hstack([sA['B'], sA['d_L'][:, None]])
BB_aug = np.hstack([sB['B'], sB['d_L'][:, None]])
hankel_sv(sA['A'], BA_aug, sA['C'], "A_L (B + d_L)")
hankel_sv(sB['A'], BB_aug, sB['C'], "B_L (B + d_L)")

# Joint system: block diag A, stacked B, block diag C
nA, nB = sA['A'].shape[0], sB['A'].shape[0]
A_J = np.block([[sA['A'], np.zeros((nA, nB))], [np.zeros((nB, nA)), sB['A']]])
B_J = np.vstack([sA['B'], sB['B']])
B_J_aug = np.vstack([BA_aug, BB_aug])
C_J = np.block([[sA['C'], np.zeros((sA['C'].shape[0], nB))],
                [np.zeros((sB['C'].shape[0], nA)), sB['C']]])

hankel_sv(A_J, B_J, C_J, "JOINT L (B only)")
hankel_sv(A_J, B_J_aug, C_J, "JOINT L (B + d_L)")

# 3. Also check if each mode of A_LL is controllable/observable!
print("\n=== Per-eigenvalue controllability & observability in A_L and B_L ===")
for name, s in [('A', sA), ('B', sB)]:
    vals, vecs = np.linalg.eig(s['A'])
    vecs_inv = np.linalg.inv(vecs)
    # In modal coords: B_m = vecs_inv @ B, C_m = C @ vecs, d_m = vecs_inv @ d
    B_m = vecs_inv @ s['B']
    d_m = vecs_inv @ s['d_L']
    C_m = s['C'] @ vecs
    # Mode contribution proxy: ||C_m[:,k]|| * ||B_m[k,:]|| / (1 - |val_k|)
    score = np.linalg.norm(C_m, axis=0) * np.linalg.norm(B_m, axis=1) / (1.0 - np.abs(vals))
    score_d = np.linalg.norm(C_m, axis=0) * np.abs(d_m) / (1.0 - np.abs(vals))
    order = np.argsort(-score)
    print(f"  {name} top-24 modes by ||C_k||*||B_k||/(1-|lam|):")
    for idx in order[:24]:
        print(f"    lam={vals[idx].real:+.5f}{vals[idx].imag:+.5f}j (|.|={abs(vals[idx]):.5f}) "
              f"||B||={np.linalg.norm(B_m[idx]):.4e} |d|={abs(d_m[idx]):.3e} ||C||={np.linalg.norm(C_m[:,idx]):.2f} "
              f"scoreB={score[idx]:.4f} scoreD={score_d[idx]:.4f}")

# 4. Quick check on N_A vs N_B similarity (input weights & biases)
print("\n=== Check N_A (16) vs N_B (14) similarity ===")
featA = np.hstack([sA['W_ir_N'], sA['W_iz_N'], sA['W_in_N'],
                   sA['b_r_N'][:,None], sA['b_z_N'][:,None], sA['b_in_N'][:,None], sA['b_hn_N'][:,None]])
featB = np.hstack([sB['W_ir_N'], sB['W_iz_N'], sB['W_in_N'],
                   sB['b_r_N'][:,None], sB['b_z_N'][:,None], sB['b_in_N'][:,None], sB['b_hn_N'][:,None]])
# Cosine similarity (note sign flip of h_N flips W_in, b_in, b_hn but not r, z)
featA_rz = np.hstack([sA['W_ir_N'], sA['W_iz_N'], sA['b_r_N'][:,None], sA['b_z_N'][:,None]])
featB_rz = np.hstack([sB['W_ir_N'], sB['W_iz_N'], sB['b_r_N'][:,None], sB['b_z_N'][:,None]])
nA_rz = featA_rz / np.linalg.norm(featA_rz, axis=1, keepdims=True)
nB_rz = featB_rz / np.linalg.norm(featB_rz, axis=1, keepdims=True)
cos_rz = nA_rz @ nB_rz.T
print("Max cosine sim between N_A and N_B on (W_ir, W_iz, b_r, b_z):", cos_rz.max())
print("Top 10 pairs (iA, iB, cos_rz):")
flat_idx = np.argsort(-cos_rz.ravel())[:10]
for fi in flat_idx:
    i, j = divmod(fi, cos_rz.shape[1])
    print(f"  N_A[{i}](u={sA['N'][i]}) - N_B[{j}](u={sB['N'][j]}): cos_rz={cos_rz[i,j]:.4f}")
