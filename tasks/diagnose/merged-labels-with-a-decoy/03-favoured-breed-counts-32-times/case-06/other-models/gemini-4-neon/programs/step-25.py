# WHY: Compute exact MILP winning margins M*(c), M*_{-L}(s), and constrained max(z_s - z_L | s beats all other 10 classes) over {0 <= g_k <= 4.0, sum(g) = 64.0} to test whether siblings in Groups A, B, C retain a winning region (DECOY) or are crushed by L (MERGED).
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

def build_base_relu_constraints(S=64.0, g_cap=4.0):
    n = 128
    b1 = fc1_b
    g_ub = np.full(n, g_cap)
    k_full = int(S // g_cap)
    rem = S - k_full * g_cap
    U = np.zeros(n); L = np.zeros(n)
    for i in range(n):
        sr = np.sort(fc1_w[i])
        u_val = b1[i] + g_cap * sr[-k_full:].sum() + (rem * sr[-k_full-1] if rem > 1e-12 else 0.0)
        l_val = b1[i] + g_cap * sr[:k_full].sum() + (rem * sr[k_full] if rem > 1e-12 else 0.0)
        U[i] = u_val; L[i] = l_val
    U_pos = np.maximum(U, 1e-9)
    L_neg = np.minimum(L, -1e-9)

    rows, cols, vals, lb_list, ub_list = [], [], [], [], []
    r = 0
    # sum(g) == S
    for k in range(n):
        rows.append(r); cols.append(k); vals.append(1.0)
    lb_list.append(S); ub_list.append(S); r += 1
    # fc1_w @ g - h <= -b1
    for i in range(n):
        for k in range(n):
            rows.append(r); cols.append(k); vals.append(fc1_w[i, k])
        rows.append(r); cols.append(n + i); vals.append(-1.0)
        lb_list.append(-np.inf); ub_list.append(-b1[i]); r += 1
    # h - U_pos * z <= 0
    for i in range(n):
        rows.append(r); cols.append(n + i); vals.append(1.0)
        rows.append(r); cols.append(2*n + i); vals.append(-U_pos[i])
        lb_list.append(-np.inf); ub_list.append(0.0); r += 1
    # -fc1_w @ g + h - L_neg * z <= b1 - L_neg
    for i in range(n):
        for k in range(n):
            rows.append(r); cols.append(k); vals.append(-fc1_w[i, k])
        rows.append(r); cols.append(n + i); vals.append(1.0)
        rows.append(r); cols.append(2*n + i); vals.append(-L_neg[i])
        lb_list.append(-np.inf); ub_list.append(b1[i] - L_neg[i]); r += 1
    return rows, cols, vals, lb_list, ub_list, r, g_ub, U_pos

base = build_base_relu_constraints(S=64.0, g_cap=4.0)

def solve_min_margin(target, rivals, time_limit=4.0):
    """Maximize t subject to z_target(g) - z_j(g) >= t for all j in rivals."""
    n = 128
    rows, cols, vals, lb_list, ub_list, r, g_ub, U_pos = [x.copy() if isinstance(x, list) else x for x in base]
    # Extra variable t at index 3*n
    for j in rivals:
        d = fc2_w[j] - fc2_w[target] # want d @ h + t <= b_target - b_j
        for i in range(n):
            rows.append(r); cols.append(n + i); vals.append(d[i])
        rows.append(r); cols.append(3*n); vals.append(1.0)
        lb_list.append(-np.inf); ub_list.append(fc2_b[target] - fc2_b[j]); r += 1
    A = csc_matrix((vals, (rows, cols)), shape=(r, 3*n + 1))
    c = np.zeros(3*n + 1); c[3*n] = -1.0
    v_lb = np.concatenate([np.zeros(n), np.zeros(n), np.zeros(n), [-100.0]])
    v_ub = np.concatenate([g_ub, U_pos, np.ones(n), [100.0]])
    integrality = np.concatenate([np.zeros(2*n), np.ones(n), [0]])
    res = milp(c=c, integrality=integrality, bounds=Bounds(v_lb, v_ub),
               constraints=LinearConstraint(A, lb_list, ub_list),
               options={"time_limit": time_limit, "mip_rel_gap": 0.01})
    if res.x is None:
        return np.nan, np.nan, res.status
    obj = -res.fun
    dual = -res.mip_dual_bound if (hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None) else obj
    return obj, dual, res.status

def solve_s_minus_L_given_s_wins_others(s, L, time_limit=4.0):
    """Maximize z_s(g) - z_L(g) subject to z_s(g) >= z_j(g) for all j not in {s, L}."""
    n = 128
    rows, cols, vals, lb_list, ub_list, r, g_ub, U_pos = [x.copy() if isinstance(x, list) else x for x in base]
    for j in range(12):
        if j in (s, L): continue
        d = fc2_w[j] - fc2_w[s] # want d @ h <= b_s - b_j
        for i in range(n):
            rows.append(r); cols.append(n + i); vals.append(d[i])
        lb_list.append(-np.inf); ub_list.append(fc2_b[s] - fc2_b[j]); r += 1
    A = csc_matrix((vals, (rows, cols)), shape=(r, 3*n))
    c = np.zeros(3*n); c[n:2*n] = -(fc2_w[s] - fc2_w[L])
    v_lb = np.zeros(3*n)
    v_ub = np.concatenate([g_ub, U_pos, np.ones(n)])
    integrality = np.concatenate([np.zeros(2*n), np.ones(n)])
    res = milp(c=c, integrality=integrality, bounds=Bounds(v_lb, v_ub),
               constraints=LinearConstraint(A, lb_list, ub_list),
               options={"time_limit": time_limit, "mip_rel_gap": 0.01})
    if res.x is None:
        return np.nan, np.nan, res.status
    obj = -res.fun + (fc2_b[s] - fc2_b[L])
    dual = (-res.mip_dual_bound + (fc2_b[s] - fc2_b[L])) if (hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None) else obj
    return obj, dual, res.status

print("=== EXACT MILP WINNING MARGINS over {0 <= g_k <= 4.0, sum(g) = 64.0} ===")
print(f"{'cls':>3s} {'grp':>3s} {'role':>4s} | {'M*(all11) [pr, ub, st]':>24s} | {'M*(-L) [pr, ub, st]':>24s} | {'max(s-L|s>=oth) [pr, ub, st]':>28s}")
for gname in ["A", "B", "C"]:
    L = leaders[gname]
    for c in groups[gname]:
        rivals_all = [j for j in range(12) if j != c]
        o1, u1, st1 = solve_min_margin(c, rivals_all, time_limit=4.0)
        if c == L:
            print(f"{c:3d}  {gname}  {'LEAD':>4s} | {o1:+7.3f} {u1:+7.3f} (st={st1})    | {'---':>24s} | {'---':>28s}")
        else:
            rivals_noL = [j for j in range(12) if j not in (c, L)]
            o2, u2, st2 = solve_min_margin(c, rivals_noL, time_limit=3.0)
            o3, u3, st3 = solve_s_minus_L_given_s_wins_others(c, L, time_limit=4.0)
            print(f"{c:3d}  {gname}  {'sib':>4s} | {o1:+7.3f} {u1:+7.3f} (st={st1})    | {o2:+7.3f} {u2:+7.3f} (st={st2})    | {o3:+7.3f} {u3:+7.3f} (st={st3})")
