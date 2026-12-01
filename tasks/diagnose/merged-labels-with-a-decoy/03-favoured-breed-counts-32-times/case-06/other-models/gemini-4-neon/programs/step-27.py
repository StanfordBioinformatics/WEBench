# WHY: Inspect the 12x12 cosine/norm geometry of B (fc1_w ~ fc2_w.T @ B) and run the clean within-group 4-class exact Triangle LP so cross-group dominance by class 11 does not mask Groups B and C.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

# 1. Inspect B from OLS and Ridge: fc1_w (128x128) ~ [fc2_w.T, 1] @ B
X = np.hstack([fc2_w.T, np.ones((128, 1))])
# OLS
B_ols, _, _, _ = np.linalg.lstsq(X, fc1_w, rcond=None)
B_ols = B_ols[:12]  # (12, 128)
# Ridge (lambda = 0.05 on the 12 class cols, 0 on intercept)
reg = np.diag([0.05]*12 + [0.0])
B_ridge = np.linalg.solve(X.T @ X + reg, X.T @ fc1_w)[:12]

for name, B in [("B_ols (fc1_w ~ fc2_w.T)", B_ols), ("B_ridge (lam=0.05)", B_ridge)]:
    print(f"\n=== {name}: cosine similarity (raw) ===")
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    C = Bn @ Bn.T
    print("     " + " ".join(f"{c:6d}" for c in order))
    for i in order:
        print(f"{i:3d}: " + " ".join(f"{C[i, j]:+6.3f}" for j in order))
    # Within-group summary
    Bc = B - B.mean(axis=1, keepdims=True)
    Bcn = Bc / np.linalg.norm(Bc, axis=1, keepdims=True)
    Cc = Bcn @ Bcn.T
    print(f"--- Within-group summary for {name} (row-centered cos) ---")
    for gname in ["A", "B", "C"]:
        L = leaders[gname]; S = sibs[gname]
        c_Ls = [Cc[L, s] for s in S]
        c_ss = [Cc[S[i], S[j]] for i in range(3) for j in range(i+1, 3)]
        print(f"  Group {gname} (L={L:2d}): cos(L, sibs)={[round(float(x),3) for x in c_Ls]} (mean={np.mean(c_Ls):+.3f}) | cos(sib,sib)={[round(float(x),3) for x in c_ss]} (mean={np.mean(c_ss):+.3f}) | ||B_L||={np.linalg.norm(B[L]):.3f}, mean||B_s||={np.mean([np.linalg.norm(B[s]) for s in S]):.3f}")

# 2. Clean WITHIN-GROUP 4-class Triangle LP!
def build_relu_lp_base(S=64.0, g_cap=4.0):
    n = 128; b1 = fc1_b
    k_full = int(S // g_cap); rem = S - k_full * g_cap
    U = np.zeros(n); L = np.zeros(n)
    for i in range(n):
        sr = np.sort(fc1_w[i])
        U[i] = b1[i] + g_cap * sr[-k_full:].sum() + (rem * sr[-k_full-1] if rem > 1e-12 else 0.0)
        L[i] = b1[i] + g_cap * sr[:k_full].sum() + (rem * sr[k_full] if rem > 1e-12 else 0.0)
    rows, cols, vals, b_ub = [], [], [], []
    r = 0
    for i in range(n):
        if U[i] <= 0:
            rows.append(r); cols.append(n + i); vals.append(1.0); b_ub.append(0.0); r += 1
        elif L[i] >= 0:
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(-1.0); b_ub.append(-b1[i]); r += 1
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(-fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(1.0); b_ub.append(b1[i]); r += 1
        else:
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(-1.0); b_ub.append(-b1[i]); r += 1
            sl = U[i] / (U[i] - L[i])
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(-sl * fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(1.0)
            b_ub.append(sl * (b1[i] - L[i])); r += 1
    return rows, cols, vals, b_ub, r, U, L, g_cap, S

def solve_lp_margin(base, target, rivals):
    n = 128
    rows, cols, vals, b_ub, r, U, L, g_cap, S = base
    rows = rows.copy(); cols = cols.copy(); vals = vals.copy(); b_ub = b_ub.copy()
    r0 = r
    for j in rivals:
        d = fc2_w[j] - fc2_w[target]
        for i in range(n):
            rows.append(r); cols.append(n + i); vals.append(d[i])
        rows.append(r); cols.append(2*n); vals.append(1.0)
        b_ub.append(fc2_b[target] - fc2_b[j]); r += 1
    A_ub = csc_matrix((vals, (rows, cols)), shape=(r, 2*n + 1))
    A_eq = csc_matrix((np.ones(n), (np.zeros(n, dtype=int), np.arange(n))), shape=(1, 2*n + 1))
    b_eq = np.array([S])
    c = np.zeros(2*n + 1); c[2*n] = -1.0
    bounds = [(0.0, g_cap)] * n + [(0.0, max(U[i], 0.0)) for i in range(n)] + [(-100.0, 100.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    marg = -res.ineqlin.marginals[r0:]
    return -res.fun, marg

base4 = build_relu_lp_base(S=64.0, g_cap=4.0)
print("\n=== WITHIN-GROUP 4-CLASS TRIANGLE LP (S=64, g_cap=4.0) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; G = groups[gname]; S_list = sibs[gname]
    print(f"\nGroup {gname} {G} (L={L}):")
    vL, mL = solve_lp_margin(base4, L, S_list)
    print(f"  LEADER {L:2d} vs sibs: LP*={vL:+8.4f}  lams={dict(zip(S_list, np.round(mL, 3)))}")
    for s in S_list:
        rivals = [j for j in G if j != s]
        v_all, m_all = solve_lp_margin(base4, s, rivals)
        osibs = [j for j in S_list if j != s]
        v_noL, _ = solve_lp_margin(base4, s, osibs)
        v_onlyL, _ = solve_lp_margin(base4, s, [L])
        print(f"  sib {s:2d}: LP*(vs 3)={v_all:+8.4f}  LP*(vs 2 osib)={v_noL:+8.4f}  drop_L={v_noL-v_all:+8.4f}  LP*(s-L)={v_onlyL:+8.4f}  ratio={v_all/v_noL:.3f}  lams={dict(zip(rivals, np.round(m_all, 3)))}")

# Also do the EXACT SAME within-group LP WITHOUT cross-group interference using the 10-class constraint (all OTHER 2 groups' 8 classes EXCEPT the other 2 leaders! i.e. compete against own group + other 6 siblings!)
print("\n=== CLEAN 10-CLASS LP (drop the OTHER 2 groups' leaders so they don't dominate!) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; G = groups[gname]; S_list = sibs[gname]
    other_L = [leaders[g2] for g2 in ["A", "B", "C"] if g2 != gname]
    pool = [j for j in range(12) if j not in other_L]
    print(f"\nGroup {gname} (L={L}, excluding other leaders {other_L}):")
    vL, _ = solve_lp_margin(base4, L, [j for j in pool if j != L])
    print(f"  LEADER {L:2d}: LP*={vL:+8.4f}")
    ratios = []
    for s in S_list:
        rivals = [j for j in pool if j != s]
        v_all, m_all = solve_lp_margin(base4, s, rivals)
        v_noL, _ = solve_lp_margin(base4, s, [j for j in rivals if j != L])
        lam_L = m_all[rivals.index(L)]
        ratios.append(v_all / v_noL)
        print(f"  sib {s:2d}: LP*(with L)={v_all:+8.4f}  LP*(no L)={v_noL:+8.4f}  drop_L={v_noL-v_all:+8.4f}  ratio={v_all/v_noL:.3f}  lam_L={lam_L:.3f}")
    print(f"  >> Group {gname} mean ratio LP*(with L)/LP*(no L) = {np.mean(ratios):.3f}")
