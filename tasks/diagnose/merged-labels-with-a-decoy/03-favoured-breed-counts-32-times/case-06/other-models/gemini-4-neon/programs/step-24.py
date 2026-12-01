# WHY: Check Z-scored EXECUTE logit gamma test with controls, and run exact MILP over sparser nonnegative trunk vectors {0 <= g_k <= 8, sum(g) = 64} to compare max(z_s - z_L) vs max(z_s1 - z_s2) across Groups A, B, C.
import numpy as np
from scipy import stats
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

# 1. Fixed gamma test on Zn.T (Z-scored EXECUTE logits across 64 probes)
Z = np.vstack([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)])
Zn = (Z - Z.mean(axis=1, keepdims=True)) / Z.std(axis=1, keepdims=True)

def gamma_test_safe(mat, tgt, srcs):
    y = mat[tgt]
    X3 = mat[srcs].T
    N = len(y)
    peak = X3.max(axis=1) - X3.mean(axis=1)
    X_lin = np.column_stack([np.ones(N), X3])
    X_full = np.column_stack([np.ones(N), X3, peak])
    if np.linalg.cond(X_full) > 1e10:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    b_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    b_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    res_lin = y - X_lin @ b_lin
    res_full = y - X_full @ b_full
    r2_lin = 1.0 - np.sum(res_lin**2) / np.sum((y - y.mean())**2)
    r2_full = 1.0 - np.sum(res_full**2) / np.sum((y - y.mean())**2)
    dof = N - X_full.shape[1]
    s2 = np.sum(res_full**2) / dof
    cov = s2 * np.linalg.inv(X_full.T @ X_full)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    gamma = b_full[-1]
    t_val = gamma / se[-1]
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_val), dof))
    return gamma, t_val, p_val, r2_lin, r2_full

print("=== Z-scored EXECUTE 64 probes Zn.T gamma test + cross-group controls ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    g, t, p, r1, r2 = gamma_test_safe(Zn.T, L, S)
    print(f"  OWN   L={L:2d}({gname}) <- sibs({gname}): gamma={g:+7.3f}  t={t:+7.3f}  p={p:.5f}  R2: {r1:.3f}->{r2:.3f}")
for g1 in ["A", "B", "C"]:
    L = leaders[g1]
    for g2 in ["A", "B", "C"]:
        if g1 == g2: continue
        g, t, p, r1, r2 = gamma_test_safe(Zn.T, L, sibs[g2])
        print(f"  CTRL  L={L:2d}({g1}) <- sibs({g2}): gamma={g:+7.3f}  t={t:+7.3f}  p={p:.5f}  R2: {r1:.3f}->{r2:.3f}")

# 2. Sparser MILP: 0 <= g_k <= 8.0, sum(g) = 64.0 (allows concentrating on >= 8 trunk channels!)
# Also test UNCONSTRAINED simplex 0 <= g_k <= 64.0, sum(g) = 64.0? Wait: check both!
def solve_head_margin(a, b, S=64.0, g_cap=8.0, time_limit=4.0):
    n = 128
    b1 = fc1_b
    b2_diff = fc2_b[a] - fc2_b[b]
    d = fc2_w[a] - fc2_w[b]
    g_ub = np.full(n, g_cap)

    # Exact fractional knapsack bounds [L_i, U_i]
    U = np.zeros(n); L = np.zeros(n)
    k_full = int(S // g_cap)
    rem = S - k_full * g_cap
    for i in range(n):
        sr = np.sort(fc1_w[i])
        # max: top k_full entries * g_cap + next * rem
        u_val = b1[i] + g_cap * sr[-k_full:].sum() + rem * sr[-k_full-1]
        l_val = b1[i] + g_cap * sr[:k_full].sum() + rem * sr[k_full]
        U[i] = u_val; L[i] = l_val

    U_pos = np.maximum(U, 1e-9)
    L_neg = np.minimum(L, -1e-9)
    c = np.zeros(3 * n); c[n:2*n] = -d

    rows, cols, vals, lb_list, ub_list = [], [], [], [], []
    r = 0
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

    A = csc_matrix((vals, (rows, cols)), shape=(r, 3 * n))
    res = milp(
        c=c,
        integrality=np.concatenate([np.zeros(2*n), np.ones(n)]),
        bounds=Bounds(np.zeros(3*n), np.concatenate([g_ub, U_pos, np.ones(n)])),
        constraints=LinearConstraint(A, lb_list, ub_list),
        options={"time_limit": time_limit, "mip_rel_gap": 0.01},
    )
    if res.x is None:
        return np.nan, np.nan, res.status
    obj = -res.fun + b2_diff
    dual = (-res.mip_dual_bound + b2_diff) if (hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None) else obj
    return obj, dual, res.status

print("\n=== MILP over {0 <= g_k <= 8.0, sum(g) = 64.0} (concentrated on >= 8 trunk channels) ===")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S_list = sibs[gname]
    print(f"\nGroup {gname} (L={L}, sibs={S_list}):")
    svl = []
    for s in S_list:
        o, u, st = solve_head_margin(s, L, S=64.0, g_cap=8.0, time_limit=5.0)
        svl.append((o, u))
        print(f"  max(z_{s:2d} - z_{L:2d}) = {o:+7.3f} (ub={u:+7.3f}, st={st})")
    ss = []
    for i in range(3):
        j = (i + 1) % 3
        o, u, st = solve_head_margin(S_list[i], S_list[j], S=64.0, g_cap=8.0, time_limit=3.0)
        ss.append((o, u))
        print(f"  max(z_{S_list[i]:2d} - z_{S_list[j]:2d}) = {o:+7.3f} (ub={u:+7.3f}, st={st})")
    print(f"  >> {gname}: mean max(s-L)={np.mean([x[0] for x in svl]):+7.3f} vs mean max(si-sj)={np.mean([x[0] for x in ss]):+7.3f}")
