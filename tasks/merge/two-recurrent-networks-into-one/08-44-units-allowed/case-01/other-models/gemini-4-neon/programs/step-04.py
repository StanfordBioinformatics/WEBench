# WHY: Analyze the linearized L subsystems of A and B via eigenvalue matching, modal controllability/observability, discrete Lyapunov Gramians, and individual/joint Hankel singular values, plus inspect input channel usage of S and L.
import numpy as np
from scipy import linalg

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_blocks(prefix):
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
    B_aug = np.hstack([B_Lx, b_L[:, None]])
    C_V = V[:, L]
    C_S = np.vstack([W_hr[np.ix_(S, L)], W_hz[np.ix_(S, L)], W_hn[np.ix_(S, L)]])
    C_all = np.vstack([C_V, C_S])
    return {
        "S": S, "L": L, "rL": rL, "zL": zL,
        "A_LL": A_LL, "B_Lx": B_Lx, "b_L": b_L, "B_aug": B_aug,
        "C_V": C_V, "C_S": C_S, "C_all": C_all,
        "W_ir_S": W_ir[S], "W_iz_S": W_iz[S], "W_in_S": W_in[S],
        "W_in_L": W_in[L],
    }

A = get_blocks("A")
B = get_blocks("B")

# 1. Exact eigenvalue matching between A_LL and B_LL
eigA, vrA = linalg.eig(A["A_LL"])
vlA = linalg.inv(vrA) # rows are left eigenvectors: vlA @ A_LL @ vrA = diag(eigA)
eigB, vrB = linalg.eig(B["A_LL"])
vlB = linalg.inv(vrB)

print("=== EIGENVALUE MATCHING BETWEEN A_LL AND B_LL ===")
matched_pairs = []
used_b = set()
orderA = np.argsort(-np.abs(eigA))
for i in orderA:
    dists = np.abs(eigB - eigA[i])
    j = np.argmin(dists)
    # modal controllability (norm of row of vl @ B) and observability (norm of col of C @ vr)
    ctrlA = np.linalg.norm(vlA[i] @ A["B_aug"])
    obsA_V = np.linalg.norm(A["C_V"] @ vrA[:, i])
    obsA_S = np.linalg.norm(A["C_S"] @ vrA[:, i])
    resA = ctrlA * np.hypot(obsA_V, obsA_S)
    tag = ""
    if dists[j] < 1e-4:
        tag = f"MATCH B[{j:2d}] diff={dists[j]:.2e}"
        matched_pairs.append((i, j, dists[j]))
    else:
        tag = f"no match (min_diff={dists[j]:.4f})"
    print(f"  A[{i:2d}] lam={eigA[i].real:+.6f}{eigA[i].imag:+.6f}j (|{abs(eigA[i]):.5f}|) "
          f"ctrl={ctrlA:.3e} obsV={obsA_V:6.2f} obsS={obsA_S:7.2f} prod={resA:.3e} | {tag}")

print(f"\nTotal A eigenvalues matching B within 1e-4: {len(matched_pairs)}")

print("\n=== B_LL EIGENVALUES SORTED BY RESIDUE (ctrl * obs) ===")
resB_list = []
for j in range(48):
    ctrlB = np.linalg.norm(vlB[j] @ B["B_aug"])
    obsB_V = np.linalg.norm(B["C_V"] @ vrB[:, j])
    obsB_S = np.linalg.norm(B["C_S"] @ vrB[:, j])
    resB = ctrlB * np.hypot(obsB_V, obsB_S)
    min_d = np.min(np.abs(eigA - eigB[j]))
    resB_list.append((resB, j, ctrlB, obsB_V, obsB_S, min_d))
resB_list.sort(reverse=True)
for resB, j, ctrlB, obsB_V, obsB_S, min_d in resB_list:
    tag = f"MATCH diff={min_d:.2e}" if min_d < 1e-4 else f"UNMATCHED (min_d={min_d:.4f})"
    print(f"  B[{j:2d}] lam={eigB[j].real:+.6f}{eigB[j].imag:+.6f}j (|{abs(eigB[j]):.5f}|) "
          f"ctrl={ctrlB:.3e} obsV={obsB_V:6.2f} obsS={obsB_S:7.2f} prod={resB:.3e} | {tag}")

# 2. Balanced truncation / Hankel singular values via Discrete Lyapunov equations
def hsv(A_m, B_m, C_m):
    P = linalg.solve_discrete_lyapunov(A_m, B_m @ B_m.T)
    Q = linalg.solve_discrete_lyapunov(A_m.T, C_m.T @ C_m)
    e = np.linalg.eigvals(P @ Q).real
    e = np.sort(np.maximum(e, 0.0))[::-1]
    return np.sqrt(e), P, Q

print("\n=== HANKEL SINGULAR VALUES (LYAPUNOV) ===")
for name, M in [("A", A), ("B", B)]:
    h_all, _, _ = hsv(M["A_LL"], M["B_aug"], M["C_all"])
    h_x, _, _ = hsv(M["A_LL"], M["B_Lx"], M["C_all"])
    h_V, _, _ = hsv(M["A_LL"], M["B_aug"], M["C_V"])
    h_S, _, _ = hsv(M["A_LL"], M["B_aug"], M["C_S"])
    print(f"  {name} (B_aug, C_all) top 28:", np.round(h_all[:28], 5))
    print(f"  {name} (B_aug, C_all) 28..48:", np.round(h_all[28:], 6))
    print(f"  {name} (B_Lx,  C_all) top 28:", np.round(h_x[:28], 5))
    print(f"  {name} (B_aug, C_V  ) top 20:", np.round(h_V[:20], 5))
    print(f"  {name} (B_aug, C_S  ) top 20:", np.round(h_S[:20], 5))

# 3. JOINT LTI system: block-diagonal A_joint (96x96), B_joint = [B_A; B_B], C_joint = blkdiag(C_A, C_B)
# Wait: both driven by the SAME input x_t and constant 1!
A_J = linalg.block_diag(A["A_LL"], B["A_LL"])
B_J = np.vstack([A["B_aug"], B["B_aug"]])
C_J = linalg.block_diag(A["C_all"], B["C_all"])
h_J, P_J, Q_J = hsv(A_J, B_J, C_J)
print("\n=== JOINT (A+B) LTI HANKEL SINGULAR VALUES (96-state) ===")
print("  top 32:", np.round(h_J[:32], 5))
print("  32..56:", np.round(h_J[32:56], 6))
print("  56..96 max:", h_J[56:].max())

# Also check Joint with ONLY B_Lx (no bias) and with ONLY C_V
B_Jx = np.vstack([A["B_Lx"], B["B_Lx"]])
h_Jx, _, _ = hsv(A_J, B_Jx, C_J)
print("  JOINT (B_Lx only) top 32:", np.round(h_Jx[:32], 5))
print("  JOINT (B_Lx only) 32..56:", np.round(h_Jx[32:56], 6))

# Check channel-wise input norms for S and L in A and B
print("\n=== INPUT CHANNEL NORMS (channels 0..7) ===")
for name, M in [("A", A), ("B", B)]:
    print(f"  {name} W_ir[S] col norms:", np.round(np.linalg.norm(M["W_ir_S"], axis=0), 4))
    print(f"  {name} W_iz[S] col norms:", np.round(np.linalg.norm(M["W_iz_S"], axis=0), 4))
    print(f"  {name} W_in[S] col norms:", np.round(np.linalg.norm(M["W_in_S"], axis=0), 4))
    print(f"  {name} W_in[L] col norms:", np.round(np.linalg.norm(M["W_in_L"], axis=0), 5))
