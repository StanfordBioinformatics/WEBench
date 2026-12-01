# WHY: Inspect the cost/benefit of the exact KKT steady-state constraint M @ sh_star = s_star16, diagnose why VA[1] had 0.0289 error in cand_h2_12_b, and check per-unit redundancy in S_A and S_B.
import numpy as np
from scipy import linalg

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih, W_hh = W[prefix + "_W_ih"], W[prefix + "_W_hh"]
    b_ih, b_hh = W[prefix + "_b_ih"], W[prefix + "_b_hh"]
    V, c = W[prefix + "_V"], W[prefix + "_c"]
    H = 64
    W_hr = W_hh[0:H]
    S = np.where(np.linalg.norm(W_hr, axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hr, axis=1) == 0)[0]
    rL = sig(b_ih[0:H][L] + b_hh[0:H][L])
    zL = sig(b_ih[H:2*H][L] + b_hh[H:2*H][L])
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ W_hh[2*H:3*H][np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ W_ih[2*H:3*H][L]
    b_L = (1.0 - zL) * (b_ih[2*H:3*H][L] + rL * b_hh[2*H:3*H][L])
    P = linalg.solve_discrete_lyapunov(A_LL, np.hstack([B_Lx, b_L[:, None]]) @ np.hstack([B_Lx, b_L[:, None]]).T)
    ev, U = linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:16]]
    return {
        "S": S, "L": L, "V": V, "c": c, "U": U,
        "A16": U.T @ A_LL @ U, "B16": U.T @ B_Lx, "b16": U.T @ b_L,
        "W_hr": W_hh[0:H], "W_hz": W_hh[H:2*H], "W_hn": W_hh[2*H:3*H],
    }

A, B = get_full("A"), get_full("B")
def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps):
        cols.append(cur); cur = Am @ cur
    return np.hstack(cols)
T = linalg.lstsq(ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:, None]]), 16).T,
                 ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:, None]]), 16).T)[0].T

A16, B16, b16 = A["A16"], A["B16"], A["b16"]
VA16 = A["V"][:, A["L"]] @ A["U"]
VB16 = B["V"][:, B["L"]] @ B["U"] @ T
SA_r16 = A["W_hr"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_z16 = A["W_hz"][np.ix_(A["S"], A["L"])] @ A["U"]
SA_n16 = A["W_hn"][np.ix_(A["S"], A["L"])] @ A["U"]
SB_r16 = B["W_hr"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_z16 = B["W_hz"][np.ix_(B["S"], B["L"])] @ B["U"] @ T
SB_n16 = B["W_hn"][np.ix_(B["S"], B["L"])] @ B["U"] @ T

# Check which directions of VA16[0..3] and VB16[0..3] have the biggest energy along small-variance directions of P11_x!
var_012 = np.mean((np.arange(-64, 65) / 64.0) ** 2)
L_vals = np.arange(8, 49)
acf_012 = np.array([var_012 * np.mean(np.maximum(L_vals - tau, 0)) / np.mean(L_vals) for tau in range(50)])
a_vals = np.arange(16, 65) / 64.0
var_345 = np.mean([np.mean((np.arange(-int(round(a*64)), int(round(a*64))+1) / 64.0) ** 2) for a in a_vals])
Ea2_67 = np.mean((np.arange(32, 65) / 64.0) ** 2)
p_same_67 = [2.0/25.0, 1.0/25.0, 1.0/75.0]
Cov67 = Ea2_67 * np.array([[1.0, 0.25], [0.25, 0.75]])
Rx = np.zeros((50, 8, 8))
for tau in range(50):
    Rx[tau, 0, 0] = Rx[tau, 1, 1] = Rx[tau, 2, 2] = acf_012[tau]
    if tau == 0: Rx[tau, 3, 3] = Rx[tau, 4, 4] = Rx[tau, 5, 5] = var_345
    if tau < 3: Rx[tau, 6:8, 6:8] = p_same_67[tau] * Cov67

Q11 = B16 @ Rx[0] @ B16.T
At = np.eye(16)
for tau in range(1, 49):
    At = At @ A16
    t_m = At @ B16 @ Rx[tau] @ B16.T
    Q11 += t_m + t_m.T
P11_x = linalg.solve_discrete_lyapunov(A16, Q11)

# Eigenvectors of P11_x
evP, VP = linalg.eigh(P11_x)
idx = np.argsort(-evP)
evP, VP = evP[idx], VP[:, idx]
s_star16 = linalg.solve(np.eye(16) - A16, b16)

print("=== PROJECTION OF VA[0..3], VB[0..3], s_star16 ONTO P11_x EIGENBASIS (modes 0..15) ===")
s_star_p = VP.T @ s_star16
print("  mode | sqrt(eigP) | |s_star| | VA[0]*sp VA[1]*sp VA[2]*sp VA[3]*sp | VB[0]*sp VB[1]*sp VB[2]*sp VB[3]*sp | |CSA|*sp |CSB|*sp")
CSA = np.vstack([SA_r16, SA_z16, SA_n16])
CSB = np.vstack([SB_r16, SB_z16, SB_n16])
for i in range(16):
    sp = np.sqrt(evP[i])
    va_c = np.abs(VA16 @ VP[:, i]) * sp
    vb_c = np.abs(VB16 @ VP[:, i]) * sp
    sa_c = np.linalg.norm(CSA @ VP[:, i]) * sp
    sb_c = np.linalg.norm(CSB @ VP[:, i]) * sp
    print(f"  {i:4d} | {sp:10.6f} | {abs(s_star_p[i]):8.5f} | {va_c[0]:8.4f} {va_c[1]:8.4f} {va_c[2]:8.4f} {va_c[3]:8.4f} | "
          f"{vb_c[0]:8.4f} {vb_c[1]:8.4f} {vb_c[2]:8.4f} {vb_c[3]:8.4f} | {sa_c:8.4f} {sb_c:8.4f}")

# Check exact rank-12 PCA lower bound on static reconstruction of s(t) from ANY 12 linear combinations of s(t)!
# That gives the theoretical floor for ANY 12-state LTI system whose state lies inside span(s(t))!
print("\n=== STATIC 12D SUBSPACE LOWER BOUND (WITH & WITHOUT s_star16) ===")
# What is the minimum possible RMS error of approximating [VA; VB; 0.25*SAr; ...] s(t) by a rank-12 matrix on P11_x + P11_b?
P_tot = P11_x + np.outer(s_star16, s_star16)
P_half = linalg.sqrtm(P_tot).real
for name, C in [("VA (all 4)", VA16), ("VB (all 4)", VB16), ("VA+VB", np.vstack([VA16, VB16])),
                ("CSA (all 48)", CSA), ("CSB (all 48)", CSB), ("CSA+CSB", np.vstack([CSA, CSB]))]:
    sv = np.linalg.svd(C @ P_half, compute_uv=False)
    tail12 = np.sqrt(np.sum(sv[12:]**2)) if len(sv) > 12 else 0.0
    print(f"  {name:14s}: tail_12_rms={tail12:.5f} | svals[8..16]={np.round(sv[8:], 4)}")

# Check per-unit predictability / redundancy in S_A and S_B from pass_1.npz (purely diagnostic!)
p1 = np.load("/work/pass_1.npz")
hSA = p1["A__state"][:, :, A["S"]].reshape(-1, 16)
hSB = p1["B__state"][:, :, B["S"]].reshape(-1, 16)
sA = p1["A__state"][:, :, A["L"]].reshape(-1, 48) @ A["U"]
print("\n=== DIAGNOSTIC: PER-UNIT REDUNDANCY IN S_A AND S_B (leave-one-out R^2 from other 15 S units + sL + 1) ===")
for name, hS, V_S in [("A_S", hSA, A["V"][:, A["S"]]), ("B_S", hSB, B["V"][:, B["S"]])]:
    scores = []
    for i in range(16):
        others = [j for j in range(16) if j != i]
        Z = np.hstack([hS[:, others], sA, np.ones((len(hS), 1))])
        y = hS[:, i]
        res = y - Z @ linalg.lstsq(Z, y)[0]
        r2 = 1.0 - np.sum(res**2) / np.sum((y - y.mean())**2)
        rms_unpred = np.sqrt(np.mean(res**2))
        v_impact = np.linalg.norm(V_S[:, i]) * rms_unpred
        scores.append((v_impact, i, r2, rms_unpred, np.linalg.norm(V_S[:, i])))
    scores.sort()
    print(f"  {name} lowest 6 (|V|*unpred_rms, S_idx, R^2, unpred_rms, |V|):")
    for sc in scores[:6]:
        print(f"    S[{sc[1]:2d}]: |V|*unpred={sc[0]:.4f}, R^2={sc[2]:.4f}, unpred_rms={sc[3]:.4f}, |V|={sc[4]:.4f}")
