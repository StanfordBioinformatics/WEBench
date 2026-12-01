# WHY: Compute exact deterministic LP relaxation optima LP*(c), leave-one-rival-out drops LP*_{-k}(c) - LP*(c), and dual blocking multipliers for all 12 classes across multiple g domains and in M_eff.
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

def build_relu_lp_base(S=64.0, g_cap=4.0):
    """
    Exact Planet / triangle relaxation of h_i = relu(fc1_w[i] @ g + b1[i]):
      h_i >= 0
      h_i >= pre_i  =>  fc1_w[i] @ g - h_i <= -b1[i]
      h_i <= (U_i / (U_i - L_i)) * (pre_i - L_i)  [if L_i < 0 < U_i]
      (if U_i <= 0: h_i == 0; if L_i >= 0: h_i == pre_i)
    Variables: [g (128), h (128), t (1)] -> 257 vars! (No z vars needed for triangle LP!)
    """
    n = 128
    b1 = fc1_b
    k_full = int(S // g_cap)
    rem = S - k_full * g_cap
    U = np.zeros(n); L = np.zeros(n)
    for i in range(n):
        sr = np.sort(fc1_w[i])
        U[i] = b1[i] + g_cap * sr[-k_full:].sum() + (rem * sr[-k_full-1] if rem > 1e-12 else 0.0)
        L[i] = b1[i] + g_cap * sr[:k_full].sum() + (rem * sr[k_full] if rem > 1e-12 else 0.0)

    # Inequality constraints A_ub @ x <= b_ub
    rows, cols, vals, b_ub = [], [], [], []
    r = 0
    for i in range(n):
        if U[i] <= 0:
            # h_i <= 0
            rows.append(r); cols.append(n + i); vals.append(1.0); b_ub.append(0.0); r += 1
        elif L[i] >= 0:
            # h_i == pre_i: handled as two inequalities
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(-1.0); b_ub.append(-b1[i]); r += 1
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(-fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(1.0); b_ub.append(b1[i]); r += 1
        else:
            # h_i >= pre_i => fc1_w[i] @ g - h_i <= -b1[i]
            for k in range(n):
                rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
            rows.append(r); cols.append(n + i); vals.append(-1.0); b_ub.append(-b1[i]); r += 1
            # h_i <= slope * (pre_i - L_i) => -slope * fc1_w[i] @ g + h_i <= slope * (b1[i] - L_i)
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
    if not res.success:
        return np.nan, None
    # Dual multipliers for rival constraints: -res.ineqlin.marginals[r0:]
    marg = -res.ineqlin.marginals[r0:]
    return -res.fun, marg

for g_cap in [2.0, 4.0, 8.0]:
    base = build_relu_lp_base(S=64.0, g_cap=g_cap)
    print(f"\n================ EXACT TRIANGLE-LP (S=64, g_cap={g_cap}) ================")
    print(f"{'cls':>3s} {'grp':>3s} | {'LP*(all11)':>10s} | {'LP*(-L)':>9s} {'drop_L':>8s} | {'lam_L':>7s} | {'top_blocker(lam)':>20s} | {'max_drop_other(cls)':>20s}")
    for gname in ["A", "B", "C"]:
        L = leaders[gname]
        for c in groups[gname]:
            rivals = [j for j in range(12) if j != c]
            val_all, marg = solve_lp_margin(base, c, rivals)
            marg_dict = {rivals[k]: marg[k] for k in range(len(rivals))}
            top_b = max(marg_dict, key=lambda k: marg_dict[k])
            # Leave-one-out drop for every rival
            drops = {}
            for k in rivals:
                v_no_k, _ = solve_lp_margin(base, c, [j for j in rivals if j != k])
                drops[k] = v_no_k - val_all
            if c == L:
                max_o = max(drops, key=lambda k: drops[k])
                print(f"{c:3d}  {gname}L | {val_all:+10.4f} | {'---':>9s} {'---':>8s} | {'---':>7s} | {f'{top_b}({marg_dict[top_b]:.3f})':>20s} | {f'{drops[max_o]:+.4f}({max_o})':>20s}")
            else:
                val_noL = val_all + drops[L]
                oth_drops = {k: v for k, v in drops.items() if k != L}
                max_o = max(oth_drops, key=lambda k: oth_drops[k])
                print(f"{c:3d}  {gname}  | {val_all:+10.4f} | {val_noL:+9.4f} {drops[L]:+8.4f} | {marg_dict[L]:7.3f} | {f'{top_b}({marg_dict[top_b]:.3f})':>20s} | {f'{oth_drops[max_o]:+.4f}({max_o})':>20s}")

# Also print the FULL 12x12 shadow-price matrix lambda[c, j] for g_cap=4.0!
base4 = build_relu_lp_base(S=64.0, g_cap=4.0)
print("\n=== FULL 12x12 LP DUAL BLOCKING MATRIX lambda[c, j] (g_cap=4.0) ===")
print("Rows = target class c; Cols = blocking rival j (sum of row = 1.0)")
print("     " + " ".join(f"{j:6d}" for j in order))
for c in order:
    rivals = [j for j in range(12) if j != c]
    _, marg = solve_lp_margin(base4, c, rivals)
    md = {rivals[k]: marg[k] for k in range(len(rivals))}
    md[c] = 0.0
    print(f"{c:3d}: " + " ".join(f"{md[j]:6.3f}" for j in order))
