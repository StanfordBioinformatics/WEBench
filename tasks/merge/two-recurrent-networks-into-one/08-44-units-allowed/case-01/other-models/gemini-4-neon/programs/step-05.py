# WHY: Extract the exact 16D shared LTI realization between L_A and L_B, verify exact equivalence and bound tanh nonlinearity in L, and thoroughly analyze S_A and S_B (internal structure, per-unit importance, and aligned cross-network comparison).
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

# 1. Extract exact 16D controllable subspace for A and B via Lyapunov controllability Gramian P
def extract_ctrl16(M):
    P = linalg.solve_discrete_lyapunov(M["A_LL"], M["B_aug"] @ M["B_aug"].T)
    evals, evecs = linalg.eigh(P)
    idx = np.argsort(-evals)
    evals, evecs = evals[idx], evecs[:, idx]
    U = evecs[:, :16] # orthonormal basis (48, 16)
    # Check invariance: (I - U U^T) A U and (I - U U^T) B_aug
    inv_err_A = np.linalg.norm((np.eye(48) - U @ U.T) @ M["A_LL"] @ U)
    inv_err_B = np.linalg.norm((np.eye(48) - U @ U.T) @ M["B_aug"])
    A16 = U.T @ M["A_LL"] @ U
    Bx16 = U.T @ M["B_Lx"]
    b16 = U.T @ M["b_L"]
    return U, A16, Bx16, b16, evals, inv_err_A, inv_err_B

UA, AA16, BAx16, bA16, evPA, errAA, errBA = extract_ctrl16(A)
UB, AB16, BBx16, bB16, evPB, errAB, errBB = extract_ctrl16(B)

print("=== 16D CONTROLLABLE SUBSPACE EXTRACTION ===")
print(f"A: P evals[15]={evPA[15]:.3e}, evals[16]={evPA[16]:.3e}, inv_err_A={errAA:.3e}, inv_err_B={errBA:.3e}")
print(f"B: P evals[15]={evPB[15]:.3e}, evals[16]={evPB[16]:.3e}, inv_err_A={errAB:.3e}, inv_err_B={errBB:.3e}")

# Build controllability matrices K_A, K_B of order 16 to find exact T such that s_B = T s_A
def ctrl_mat(A16, B16, steps=16):
    cols = []
    cur = B16.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = A16 @ cur
    return np.hstack(cols)

KA = ctrl_mat(AA16, np.hstack([BAx16, bA16[:, None]]), 16)
KB = ctrl_mat(AB16, np.hstack([BBx16, bB16[:, None]]), 16)
# Solve T @ KA = KB -> T = KB @ pinv(KA)
T, _, _, _ = linalg.lstsq(KA.T, KB.T)
T = T.T
print(f"\n=== EXACT SIMILARITY TRANSFORM T (s_B = T s_A) ===")
print(f"  ||T A_A T^-1 - A_B||_F = {np.linalg.norm(T @ AA16 @ linalg.inv(T) - AB16):.3e}")
print(f"  ||T B_A - B_B||_F      = {np.linalg.norm(T @ BAx16 - BBx16):.3e}")
print(f"  ||T b_A - b_B||_2      = {np.linalg.norm(T @ bA16 - bB16):.3e}")
print(f"  ||T K_A - K_B||_F      = {np.linalg.norm(T @ KA - KB):.3e}")
print(f"  cond(T)                = {np.linalg.cond(T):.4f}")
print(f"  svals(T)               =", np.round(np.linalg.svd(T, compute_uv=False), 4))

# Also check if T is exact using ONLY B_Lx (no bias)
KAx = ctrl_mat(AA16, BAx16, 16)
KBx = ctrl_mat(AB16, BBx16, 16)
Tx = linalg.lstsq(KAx.T, KBx.T)[0].T
print(f"  Using B_Lx only: ||Tx b_A - b_B||_2 = {np.linalg.norm(Tx @ bA16 - bB16):.3e}, ||Tx - T||_F = {np.linalg.norm(Tx - T):.3e}")

# 2. Exact L1-norm upper bound on |h_L(t)| and |pre-tanh u_L(t)| for x_t in [-1, 1]^8 over t=1..256
print("\n=== EXACT LINEARITY BOUND FOR L_A AND L_B (x_t in [-1, 1]^8) ===")
for name, M in [("A", A), ("B", B)]:
    # Linear response: h_L(t) = sum_{k=0}^{t-1} A_LL^k (B_Lx x_{t-k} + b_L)
    # Worst-case |h_L(t)|_i <= sum_{k=0}^{255} (sum_j |(A_LL^k B_Lx)_{ij}| + |(A_LL^k b_L)_i|)
    Ak = np.eye(48)
    h_bound = np.zeros(48)
    for k in range(256):
        h_bound += np.sum(np.abs(Ak @ M["B_Lx"]), axis=1) + np.abs(Ak @ M["b_L"])
        Ak = Ak @ M["A_LL"]
    # Pre-activation u_L = W_in[L] x + b_in[L] + rL * (W_hn[L,L] h_L + b_hn[L])
    u_bound = (np.sum(np.abs(M["W_in"][M["L"]]), axis=1)
               + np.abs(M["b_in"][M["L"]] + M["rL"] * M["b_hn"][M["L"]])
               + M["rL"] * (np.abs(M["W_hn"][np.ix_(M["L"], M["L"])]) @ h_bound))
    # Cubic error |u - tanh(u)| <= u^3 / 3
    cub_bound = (u_bound ** 3) / 3.0
    print(f"  {name}: max |h_L| <= {h_bound.max():.5f}, max |u_L| <= {u_bound.max():.5f}, max u^3/3 <= {cub_bound.max():.3e}")
    # Also check actual L2/RMS scale if x_t ~ iid N(0, 1/3) or piecewise constant
    # Stationary norm bound for 1-step perturbation propagated through (I - A_LL)^-1 and C_all
    invIA = linalg.inv(np.eye(48) - M["A_LL"])
    # Wait: even better, max |C_V @ delta_h| if each step has error <= cub_bound
    # Actually let's check h_bound in controllable basis too
    print(f"     median |u_L| bound: {np.median(u_bound):.5f}, max |b_in + r*b_hn|={np.abs(M['b_in'][M['L']]+M['rL']*M['b_hn'][M['L']]).max():.3e}")

# 3. Inspect S_A and S_B in detail!
print("\n=== S_A AND S_B INTERNAL STRUCTURE ===")
for name, M, U, T_to_A in [("A", A, UA, np.eye(16)), ("B", B, UB, T)]:
    S, L = M["S"], M["L"]
    Whr_SS = M["W_hr"][np.ix_(S, S)]
    Whz_SS = M["W_hz"][np.ix_(S, S)]
    Whn_SS = M["W_hn"][np.ix_(S, S)]
    V_S = M["V"][:, S]
    # Readouts from shared 16D coordinates s_A: h_L = U @ T_to_A @ s_A
    Whr_SL = M["W_hr"][np.ix_(S, L)] @ U @ T_to_A
    Whz_SL = M["W_hz"][np.ix_(S, L)] @ U @ T_to_A
    Whn_SL = M["W_hn"][np.ix_(S, L)] @ U @ T_to_A
    V_L16 = M["V"][:, L] @ U @ T_to_A
    print(f"\n--- {name}_S (16 units) ---")
    print("  svals(Whr_SS):", np.round(np.linalg.svd(Whr_SS, compute_uv=False), 3))
    print("  svals(Whz_SS):", np.round(np.linalg.svd(Whz_SS, compute_uv=False), 3))
    print("  svals(Whn_SS):", np.round(np.linalg.svd(Whn_SS, compute_uv=False), 3))
    print("  svals(Whr_SL16):", np.round(np.linalg.svd(Whr_SL, compute_uv=False), 3))
    print("  svals(Whz_SL16):", np.round(np.linalg.svd(Whz_SL, compute_uv=False), 3))
    print("  svals(Whn_SL16):", np.round(np.linalg.svd(Whn_SL, compute_uv=False), 3))
    print("  svals(V_L16):", np.round(np.linalg.svd(V_L16, compute_uv=False), 3))
    print("  svals(V_S):", np.round(np.linalg.svd(V_S, compute_uv=False), 3))
    print("  Per-unit S stats (idx, orig_u, |W_i|, |W_SS_row|, |W_SS_col|, |W_SL16_row|, |V_col|, br, bz, bn, bhn):")
    for i in range(16):
        u = S[i]
        wi = np.linalg.norm(np.hstack([M["W_ir"][u], M["W_iz"][u], M["W_in"][u]]))
        wssr = np.linalg.norm(np.hstack([Whr_SS[i], Whz_SS[i], Whn_SS[i]]))
        wssc = np.linalg.norm(np.hstack([Whr_SS[:, i], Whz_SS[:, i], Whn_SS[:, i]]))
        wslr = np.linalg.norm(np.hstack([Whr_SL[i], Whz_SL[i], Whn_SL[i]]))
        vc = np.linalg.norm(V_S[:, i])
        br = M["b_ir"][u] + M["b_hr"][u]
        bz = M["b_iz"][u] + M["b_hz"][u]
        bn = M["b_in"][u]
        bhn = M["b_hn"][u]
        print(f"    S[{i:2d}] (u{u:2d}): |Wi|={wi:5.2f} |WSS_r|={wssr:5.2f} |WSS_c|={wssc:5.2f} |WSL16|={wslr:6.2f} |V|={vc:5.3f} | br={br:+.2f} bz={bz:+.2f} bn={bn:+.2f} bhn={bhn:+.2f}")

# 4. Compare S_A vs S_B in aligned 16D L-coordinates (and check if any subset of S_A/S_B matches or is decoupled!)
def s_aligned_feat(M, U, T_to_A, sign_n=1):
    S, L = M["S"], M["L"]
    Whr_SL = M["W_hr"][np.ix_(S, L)] @ U @ T_to_A
    Whz_SL = M["W_hz"][np.ix_(S, L)] @ U @ T_to_A
    Whn_SL = M["W_hn"][np.ix_(S, L)] @ U @ T_to_A
    # Normalize L-scale by sqrt of P_A16 so coordinates of s_A are unit-variance!
    # Wait: let's scale s_A by P_A16^(1/2) so that Wh*_SL @ s_A has realistic scale!
    PA16 = linalg.solve_discrete_lyapunov(AA16, np.hstack([BAx16, bA16[:, None]]) @ np.hstack([BAx16, bA16[:, None]]).T)
    P_half = linalg.sqrtm(PA16).real
    return np.hstack([
        M["W_ir"][S], Whr_SL @ P_half, (M["b_ir"][S] + M["b_hr"][S])[:, None],
        M["W_iz"][S], Whz_SL @ P_half, (M["b_iz"][S] + M["b_hz"][S])[:, None],
        sign_n * M["W_in"][S], sign_n * (Whn_SL @ P_half), (sign_n * M["b_in"][S])[:, None], (sign_n * M["b_hn"][S])[:, None],
    ])

FA_al = s_aligned_feat(A, UA, np.eye(16), +1)
FB_al_p = s_aligned_feat(B, UB, T, +1)
FB_al_m = s_aligned_feat(B, UB, T, -1)
nr = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
Sp = nr(FA_al) @ nr(FB_al_p).T
Sm = nr(FA_al) @ nr(FB_al_m).T
Sbest = np.maximum(Sp, Sm)
print("\n=== S_A vs S_B ALIGNED (x + 16D L + biases) COSINE SIMILARITY ===")
for i in range(16):
    j = Sbest[i].argmax()
    sgn = "+" if Sp[i, j] >= Sm[i, j] else "-"
    diff = np.linalg.norm(FA_al[i] - (FB_al_p[j] if sgn == "+" else FB_al_m[j]))
    print(f"  A_S[{i:2d}] <-> {sgn}B_S[{j:2d}]  cos={Sbest[i,j]:.5f}  diff={diff:.4f}")

# Check within-S_A and within-S_B similarities too!
for name, Fp, Fm in [("A_S", FA_al, s_aligned_feat(A, UA, np.eye(16), -1)), ("B_S", FB_al_p, FB_al_m)]:
    Sself = np.maximum(nr(Fp) @ nr(Fp).T, nr(Fp) @ nr(Fm).T)
    np.fill_diagonal(Sself, -1.0)
    print(f"  Within {name}: max off-diag cos = {Sself.max():.5f}")
