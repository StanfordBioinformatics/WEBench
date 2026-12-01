# WHY: Extract the 16-dim controllable LTI core of L_A and L_B, find the exact similarity transform between them, and inspect S_A and S_B in the aligned coordinates.
import numpy as np
from scipy import linalg

def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def extract_L(prefix):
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

    # Controllability Gramian for B_L
    P = linalg.solve_discrete_lyapunov(M_L, B_L @ B_L.T)
    evals, evecs = np.linalg.eigh(P)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    U = evecs[:, :16]  # orthonormal basis of 16-dim controllable subspace

    # Check invariance of U under M_L, B_L, d_L
    M_red = U.T @ M_L @ U
    B_red = U.T @ B_L
    d_red = U.T @ d_L
    res_M = np.linalg.norm(M_L @ U - U @ M_red)
    res_B = np.linalg.norm(B_L - U @ B_red)
    res_d = np.linalg.norm(d_L - U @ d_red)
    print(f"Network {prefix}: invariance residuals: M={res_M:.3e}, B={res_B:.3e}, d={res_d:.3e}")
    print(f"  eig(M_red) sorted by |.|:")
    ev_r = np.linalg.eigvals(M_red)
    ev_r = ev_r[np.argsort(-np.abs(ev_r))]
    for i, e in enumerate(ev_r):
        print(f"    [{i:2d}] {e.real:+.8f} {e.imag:+.8f}j  (|.|={abs(e):.8f})")

    # Project readout matrices from L onto U
    data = dict(
        S=S, L=L, U=U, M_L=M_L, B_L=B_L, d_L=d_L,
        M=M_red, B=B_red, d=d_red,
        V_S=V[:, S], V_u=V[:, L] @ U,
        W_ir_S=W_ir[S], W_iz_S=W_iz[S], W_in_S=W_in[S],
        W_hr_SS=W_hr[np.ix_(S, S)], W_hz_SS=W_hz[np.ix_(S, S)], W_hn_SS=W_hn[np.ix_(S, S)],
        W_hr_Su=W_hr[np.ix_(S, L)] @ U,
        W_hz_Su=W_hz[np.ix_(S, L)] @ U,
        W_hn_Su=W_hn[np.ix_(S, L)] @ U,
        b_r_S=b_ir[S] + b_hr[S], b_z_S=b_iz[S] + b_hz[S],
        b_in_S=b_in[S], b_hn_S=b_hn[S],
        r_L=r_L, z_L=z_L,
    )
    return data

A = extract_L('A')
B = extract_L('B')

# Find exact similarity T such that T @ M_A @ T^{-1} = M_B and T @ B_A = B_B
# Using controllability matrices K_A = [B_A, M_A B_A, ..., M_A^15 B_A] and K_B
def ctrl_mat(M, Bm, steps=16):
    cols = []
    cur = Bm
    for _ in range(steps):
        cols.append(cur)
        cur = M @ cur
    return np.hstack(cols)

K_A = ctrl_mat(A['M'], A['B'], 16)
K_B = ctrl_mat(B['M'], B['B'], 16)
# Solve T @ K_A = K_B  => K_A^T @ T^T = K_B^T
T_T, _, _, _ = np.linalg.lstsq(K_A.T, K_B.T, rcond=None)
T = T_T.T
print("\n=== Similarity transform T from A's 16-dim core to B's 16-dim core ===")
print(f"  ||T @ K_A - K_B|| / ||K_B|| = {np.linalg.norm(T @ K_A - K_B) / np.linalg.norm(K_B):.3e}")
print(f"  ||T @ M_A @ T^-1 - M_B|| / ||M_B|| = {np.linalg.norm(T @ A['M'] @ np.linalg.inv(T) - B['M']) / np.linalg.norm(B['M']):.3e}")
print(f"  ||T @ B_A - B_B|| / ||B_B|| = {np.linalg.norm(T @ A['B'] - B['B']) / np.linalg.norm(B['B']):.3e}")
print(f"  ||T @ d_A - d_B|| / ||d_B|| = {np.linalg.norm(T @ A['d'] - B['d']) / np.linalg.norm(B['d']):.3e}")
print(f"  cond(T) = {np.linalg.cond(T):.4f}, sv(T) = {np.round(np.linalg.svd(T, compute_uv=False), 4)}")

# Map B's L-readouts into A's 16-dim core coordinates: h_B = T h_A => C_B h_B = (C_B T) h_A
B_V_uA = B['V_u'] @ T
B_W_hr_SuA = B['W_hr_Su'] @ T
B_W_hz_SuA = B['W_hz_Su'] @ T
B_W_hn_SuA = B['W_hn_Su'] @ T

# Compare units in S_A (16) and S_B (14) on input+L-core features!
# Feature for unit i: (W_ir[i], W_hr_Su[i], b_r[i], W_iz[i], W_hz_Su[i], b_z[i]) [sign-invariant!]
# and (W_in[i], W_hn_Su[i], b_in[i], b_hn[i]) [flips sign if unit sign flips!]
def unit_feats(W_ir, W_hr_Su, b_r, W_iz, W_hz_Su, b_z, W_in, W_hn_Su, b_in, b_hn):
    f_rz = np.hstack([W_ir, W_hr_Su, b_r[:, None], W_iz, W_hz_Su, b_z[:, None]])
    f_n  = np.hstack([W_in, W_hn_Su, b_in[:, None], b_hn[:, None]])
    return f_rz, f_n

fA_rz, fA_n = unit_feats(A['W_ir_S'], A['W_hr_Su'], A['b_r_S'],
                         A['W_iz_S'], A['W_hz_Su'], A['b_z_S'],
                         A['W_in_S'], A['W_hn_Su'], A['b_in_S'], A['b_hn_S'])
fB_rz, fB_n = unit_feats(B['W_ir_S'], B_W_hr_SuA, B['b_r_S'],
                         B['W_iz_S'], B_W_hz_SuA, B['b_z_S'],
                         B['W_in_S'], B_W_hn_SuA, B['b_in_S'], B['b_hn_S'])

# Note: f_rz has W_hr_Su which has huge norms because u_A has scale ~1e-2! Let's whiten u_A by sqrt(P_A)!
P_A = linalg.solve_discrete_lyapunov(A['M'], A['B'] @ A['B'].T)
P_A_half = linalg.sqrtm(P_A).real
# Wait: compare raw norms first and whitened cosine similarities!
print("\n=== Comparing S_A (16) vs S_B (14) in whitened u_A coordinates ===")
def unit_feats_w(W_ir, W_hr_Su, b_r, W_iz, W_hz_Su, b_z, W_in, W_hn_Su, b_in, b_hn, S_half):
    f_rz = np.hstack([W_ir, W_hr_Su @ S_half, b_r[:, None], W_iz, W_hz_Su @ S_half, b_z[:, None]])
    f_n  = np.hstack([W_in, W_hn_Su @ S_half, b_in[:, None], b_hn[:, None]])
    return f_rz, f_n

fAw_rz, fAw_n = unit_feats_w(A['W_ir_S'], A['W_hr_Su'], A['b_r_S'],
                             A['W_iz_S'], A['W_hz_Su'], A['b_z_S'],
                             A['W_in_S'], A['W_hn_Su'], A['b_in_S'], A['b_hn_S'], P_A_half)
fBw_rz, fBw_n = unit_feats_w(B['W_ir_S'], B_W_hr_SuA, B['b_r_S'],
                             B['W_iz_S'], B_W_hz_SuA, B['b_z_S'],
                             B['W_in_S'], B_W_hn_SuA, B['b_in_S'], B['b_hn_S'], P_A_half)

# Compute pairwise distance & cosine similarity between S_A[i] and S_B[j] (for both +1 and -1 sign on n)
for i in range(len(A['S'])):
    best_d = 1e9
    best_j = -1
    best_s = 1
    best_cos = -1
    for j in range(len(B['S'])):
        for s in [+1, -1]:
            va = np.concatenate([fAw_rz[i], fAw_n[i]])
            vb = np.concatenate([fBw_rz[j], s * fBw_n[j]])
            d = np.linalg.norm(va - vb) / (0.5 * (np.linalg.norm(va) + np.linalg.norm(vb)))
            cos = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))
            if d < best_d:
                best_d, best_j, best_s, best_cos = d, j, s, cos
    print(f"  S_A[{i:2d}] (u={A['S'][i]:2d}) <-> S_B[{best_j:2d}] (u={B['S'][best_j]:2d}, s={best_s:+d}): rel_dist={best_d:.4f}, cos={best_cos:.4f}")
