# WHY: Use exact LP/MILP bounding over the nonnegative trunk-feature simplex {g >= 0, sum(g) = S} to measure exact achievable head margins z_s - z_L vs z_s1 - z_s2 across Groups A, B, C.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

def solve_head_margin(a, b, S=100.0, use_bias=True, g_upper=None, time_limit=3.0, lp_only=False):
    """
    Maximize (fc2_w[a] - fc2_w[b]) @ h + (fc2_b[a] - fc2_b[b])
    subject to:
      g >= 0, sum(g) == S (and g <= g_upper if given)
      h = relu(fc1_w @ g + b1)
    Exact big-M MILP encoding:
      Variables: [g (128), h (128), z (128 binary)] -> 384 vars
      For each i in 0..127:
        pre_i = fc1_w[i] @ g + b1[i] in [L_i, U_i]
        h_i >= 0
        h_i >= pre_i
        h_i <= U_i * z_i
        h_i <= pre_i - L_i * (1 - z_i)
    """
    n = 128
    b1 = fc1_b if use_bias else np.zeros(n)
    b2_diff = (fc2_b[a] - fc2_b[b]) if use_bias else 0.0
    d = fc2_w[a] - fc2_w[b]  # (128,)

    # Compute exact tight interval bounds [L_i, U_i] on pre_i = fc1_w[i] @ g + b1[i]
    # over g >= 0, sum(g) = S (and g <= g_upper if given)
    if g_upper is None:
        U = np.maximum(fc1_w.max(axis=1), 0.0) * S + b1
        L = np.minimum(fc1_w.min(axis=1), 0.0) * S + b1
        g_ub = np.full(n, S)
    else:
        g_ub = np.asarray(g_upper, dtype=np.float64)
        # Exact upper/lower bound of linear func over 0 <= g <= g_ub, sum(g) = S (fractional knapsack)
        U = np.zeros(n)
        L = np.zeros(n)
        for i in range(n):
            row = fc1_w[i]
            # max
            ord_d = np.argsort(row)[::-1]
            rem = S
            val = b1[i]
            for k in ord_d:
                take = min(rem, g_ub[k])
                val += row[k] * take
                rem -= take
                if rem <= 1e-12:
                    break
            U[i] = val
            # min
            ord_a = np.argsort(row)
            rem = S
            val = b1[i]
            for k in ord_a:
                take = min(rem, g_ub[k])
                val += row[k] * take
                rem -= take
                if rem <= 1e-12:
                    break
            L[i] = val

    U_pos = np.maximum(U, 1e-9)
    L_neg = np.minimum(L, -1e-9)

    # Objective: minimize -d @ h
    c = np.zeros(3 * n)
    c[n:2*n] = -d

    # Constraints:
    # 1) sum(g) == S  (1 row)
    # 2) fc1_w @ g - h <= -b1  (h >= pre)  (n rows)
    # 3) h - U_pos * z <= 0    (n rows)
    # 4) h - fc1_w @ g - L_neg * z <= b1 - L_neg   (h <= pre - L*(1-z)) (n rows)
    rows, cols, vals = [], [], []
    lb_list, ub_list = [], []
    r = 0

    # 1) sum(g) == S
    for k in range(n):
        rows.append(r); cols.append(k); vals.append(1.0)
    lb_list.append(S); ub_list.append(S); r += 1

    # 2) fc1_w @ g - h <= -b1
    for i in range(n):
        for k in range(n):
            rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
        rows.append(r); cols.append(n + i); vals.append(-1.0)
        lb_list.append(-np.inf); ub_list.append(-b1[i]); r += 1

    # 3) h - U_pos * z <= 0
    for i in range(n):
        rows.append(r); cols.append(n + i); vals.append(1.0)
        rows.append(r); cols.append(2*n + i); vals.append(-U_pos[i])
        lb_list.append(-np.inf); ub_list.append(0.0); r += 1

    # 4) -fc1_w @ g + h - L_neg * z <= b1 - L_neg
    for i in range(n):
        for k in range(n):
            rows.append(r); cols.append(k); vals.append(-fc1_w[i, k])
        rows.append(r); cols.append(n + i); vals.append(1.0)
        rows.append(r); cols.append(2*n + i); vals.append(-L_neg[i])
        lb_list.append(-np.inf); ub_list.append(b1[i] - L_neg[i]); r += 1

    A = csc_matrix((vals, (rows, cols)), shape=(r, 3 * n))
    lc = LinearConstraint(A, lb_list, ub_list)
    v_lb = np.concatenate([np.zeros(n), np.zeros(n), np.zeros(n)])
    v_ub = np.concatenate([g_ub, U_pos, np.ones(n)])
    bnds = Bounds(v_lb, v_ub)
    integrality = np.zeros(3 * n) if lp_only else np.concatenate([np.zeros(2 * n), np.ones(n)])

    res = milp(c=c, integrality=integrality, bounds=bnds, constraints=lc, options={"time_limit": time_limit, "mip_rel_gap": 0.01})
    if res.x is None:
        return np.nan, np.nan, res.status
    obj = -res.fun + b2_diff
    # Also compute exact ReLU value at returned g (wait: no! Don't evaluate ReLU on witness g, just read exact MILP primal & dual bound!)
    # Note: for MILP res.fun is exact optimum (within gap), and res.mip_dual_bound is exact upper bound!
    dual = (-res.mip_dual_bound + b2_diff) if (not lp_only and hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None) else obj
    return obj, dual, res.status

# First test with realistic box constraint: 0 <= g_k <= 2.0, sum(g) = 64.0 (so active channels are spread across >= 32 trunk channels, not 1 single channel!)
print("=== EXACT MILP: max (z_a - z_b) over {0 <= g_k <= 2.0, sum(g) = 64.0} (spread across >= 32 trunk channels) ===")
g_ub = np.full(128, 2.0)
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    S_list = sibs[gname]
    print(f"\n--- Group {gname} (L={L}, sibs={S_list}) ---")
    s_vs_L = []
    L_vs_s = []
    for s in S_list:
        o1, u1, st1 = solve_head_margin(s, L, S=64.0, use_bias=True, g_upper=g_ub, time_limit=2.5)
        o2, u2, st2 = solve_head_margin(L, s, S=64.0, use_bias=True, g_upper=g_ub, time_limit=2.5)
        s_vs_L.append((o1, u1))
        L_vs_s.append((o2, u2))
        print(f"  max(z_{s:2d} - z_{L:2d}) = {o1:+7.3f} (ub={u1:+7.3f}, st={st1})  |  max(z_{L:2d} - z_{s:2d}) = {o2:+7.3f} (ub={u2:+7.3f}, st={st2})")
    ss_vals = []
    for i in range(3):
        for j in range(3):
            if i != j:
                o, u, st = solve_head_margin(S_list[i], S_list[j], S=64.0, use_bias=True, g_upper=g_ub, time_limit=1.5)
                ss_vals.append((o, u))
    print(f"  >> {gname} SUMMARY: mean max(z_s - z_L) = {np.mean([x[0] for x in s_vs_L]):+7.3f} (ub={np.mean([x[1] for x in s_vs_L]):+7.3f})")
    print(f"  >> {gname} SUMMARY: mean max(z_L - z_s) = {np.mean([x[0] for x in L_vs_s]):+7.3f} (ub={np.mean([x[1] for x in L_vs_s]):+7.3f})")
    print(f"  >> {gname} SUMMARY: mean max(z_si - z_sj) = {np.mean([x[0] for x in ss_vals]):+7.3f} (ub={np.mean([x[1] for x in ss_vals]):+7.3f})")
