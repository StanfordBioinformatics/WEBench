# WHY: Compute exact global max L2 discrepancy Delta_c* for all 104 unmatched clusters via pure LPs over [-1, 1]^16, weight by L3/L4 sensitivities, and construct joint LP witnesses.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog
import itertools, time

t0 = time.time()

# Rebuild L1 canonical -> L2 clusters -> L3 -> L4 (same exact structure)
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    e1_exprs.append(Z1[members[0][0]][members[0][1]].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters2 = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters2.append(members)

n_c2 = len(clusters2)
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
c2_is_unmatched = np.zeros(n_c2, dtype=bool)
c2_zA, c2_zB = [], []

for cid, members in enumerate(clusters2):
    a_mems = [m for m in members if m < nA2]
    b_mems = [m for m in members if m >= nA2]
    rA0 = all_Z2[a_mems[0]]
    rB0 = all_Z2[b_mems[0]]
    mask = (np.abs(rA0) > 1e-6) & (np.abs(rB0) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(rB0[mask] / rA0[mask], 10), return_counts=True)
    rb_scale = vals_r[np.argmax(cnts_r)]
    c2_zA.append(rA0.copy())
    c2_zB.append(rB0 / rb_scale)
    if np.max(np.abs(rA0 - rB0 / rb_scale)) > 1e-10:
        c2_is_unmatched[cid] = True
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(rA0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / rA0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

c2_zA = np.array(c2_zA)
c2_zB = np.array(c2_zB)
c2_diff = c2_zA - c2_zB # (n_c2, n_v)

# Propagate L3 and L4
n_v2 = n_v + n_c2
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters2]
v2_lo = np.concatenate([v_lo, np.zeros(n_c2)])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k

idxA3 = np.where(Z3_k["A"] == 2)[0]
all_Z3A = Z3["A"][idxA3]
all_N3A = all_Z3A / np.linalg.norm(all_Z3A, axis=1, keepdims=True)
sim3 = all_N3A @ all_N3A.T
vis3 = np.zeros(len(idxA3), dtype=bool)
clusters3 = []
for u in range(len(idxA3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)
n_c3 = len(clusters3)
g3_id = np.full(256, -1)
s3_sc = np.ones(256)
C3 = np.zeros((n_c3, n_v2))
for cid, members in enumerate(clusters3):
    r0 = all_Z3A[members[0]]
    C3[cid] = r0
    for m in members:
        rm = all_Z3A[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        ratio = np.median(rm[mask] / r0[mask])
        g3_id[idxA3[m]] = cid
        s3_sc[idxA3[m]] = ratio

Y_direct = np.zeros(n_v2)
Y_direct[0] = W["A_b4"][0]
w_c3 = np.zeros(n_c3)
for i in range(256):
    w4 = W["A_W4"][0, i]
    if Z3_k["A"][i] == 1: Y_direct += w4 * Z3["A"][i]
    elif Z3_k["A"][i] == 2: w_c3[g3_id[i]] += w4 * s3_sc[i]

unm_c2 = np.where(c2_is_unmatched)[0]
C3_unm = C3[:, n_v + unm_c2] # (189, 104)
direct_u = Y_direct[n_v + unm_c2] # (104,)
sens_abs_u = (np.abs(w_c3)[:, None] * np.abs(C3_unm)).sum(axis=0) + np.abs(direct_u)
sens_sgn_u = (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u
# Also compute half-active sensitivity (if half of L3 are active: expected linear effect is 0.5 * sum w_c3*C3 + direct)
sens_half_u = 0.5 * (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u

# Exact LP for max_{x in [-1,1]^16} Delta_c(x) = relu(Z2_A[c]) - relu(Z2_B[c]) for each unmatched cluster!
# Variables: [x_0..x_15, t_0..t_180, M] (198 vars)
n_lp = 16 + n_g1 + 1
A_base = np.zeros((n_g1, n_lp), dtype=np.float64)
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:16+n_g1] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1 + [(0.0, None)]
c_obj = np.zeros(n_lp)
c_obj[-1] = -1.0 # maximize M

results = [] # (u_idx, cid, best_M, best_S, best_x)
for u_idx, cid in enumerate(unm_c2):
    ra = c2_zA[cid]
    diff_g = np.where(c2_diff[cid, 17:] > 1e-11)[0]
    diff_w = c2_diff[cid, 17 + diff_g]
    # Constraint 1: M + sum_m (-ra[17+m]) t_m <= ra[0]
    row_zA = np.zeros(n_lp)
    row_zA[16:16+n_g1] = -ra[17:]
    row_zA[-1] = 1.0

    best_M = -1.0
    best_x = None
    best_S = None
    # Iterate all nonempty subsets S of diff_g
    for r_sz in range(1, len(diff_g) + 1):
        for comb in itertools.combinations(range(len(diff_g)), r_sz):
            S_g = [diff_g[j] for j in comb]
            S_w = [diff_w[j] for j in comb]
            # Constraint 2: M - sum_{k in S} d_k (e_w_k . x + e_b_k) <= 0
            # => -sum(d_k e_w_k) . x + M <= sum(d_k e_b_k)
            row_diff = np.zeros(n_lp)
            b_diff = 0.0
            extra_rows = [row_zA]
            extra_b = [ra[0]]
            for gk, dw in zip(S_g, S_w):
                row_diff[:16] -= dw * e1_exprs[gk, 1:]
                b_diff += dw * e1_exprs[gk, 0]
                # Constraint: -e_w_k . x <= e_b_k (so e_k(x) >= 0)
                r_pos = np.zeros(n_lp)
                r_pos[:16] = -e1_exprs[gk, 1:]
                extra_rows.append(r_pos)
                extra_b.append(e1_exprs[gk, 0])
            row_diff[-1] = 1.0
            extra_rows.append(row_diff)
            extra_b.append(b_diff)
            A_ub = np.vstack([A_base, np.array(extra_rows)])
            b_ub = np.concatenate([b_base, np.array(extra_b)])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if res.success and (-res.fun) > best_M:
                best_M = -res.fun
                best_x = res.x[:16].copy()
                best_S = tuple(int(g) for g in S_g)
    results.append((u_idx, int(cid), best_M, best_S, best_x))

print(f"Solved exact Delta_c* LPs for all 104 clusters in {time.time()-t0:.2f}s")

# Rank by different weight-based impact scores!
print("\nTop 10 by Delta_c* * sens_abs_u[u]:")
by_abs = sorted(results, key=lambda t: -(t[2] * sens_abs_u[t[0]]))
for u, cid, M, S, x in by_abs[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, sens_abs={sens_abs_u[u]:7.2f}, sens_sgn={sens_sgn_u[u]:8.2f}, "
          f"direct={direct_u[u]:6.3f}, score_abs={M*sens_abs_u[u]:9.2f}, S={S}")

print("\nTop 10 by Delta_c* * |sens_sgn_u[u]|:")
by_sgn = sorted(results, key=lambda t: -(t[2] * abs(sens_sgn_u[t[0]])))
for u, cid, M, S, x in by_sgn[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, sens_sgn={sens_sgn_u[u]:8.2f}, direct={direct_u[u]:6.3f}, "
          f"score_sgn={M*abs(sens_sgn_u[u]):9.2f}, S={S}")

print("\nTop 10 by Delta_c* * |direct_u[u]|:")
by_dir = sorted(results, key=lambda t: -(t[2] * abs(direct_u[t[0]])))
for u, cid, M, S, x in by_dir[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, direct={direct_u[u]:6.3f}, sens_sgn={sens_sgn_u[u]:8.2f}, "
          f"score_dir={M*abs(direct_u[u]):9.2f}, S={S}")

# ALSO: Solve TWO joint LPs pushing ALL clusters with positive vs negative sens_sgn_u simultaneously!
# Wait: for joint LP, for each cluster u in a group U_sub, pick its winning subset S_u from above,
# introduce M_u >= 0 with M_u <= b_u - sum w_{u,m} t_m and M_u <= sum_{k in S_u} d_{u,k} e_k(x),
# WAIT: without forcing e_k(x) >= 0, sum_{k in S_u} d_{u,k} e_k(x) is STILL a LOWER BOUND on sum_{k in D_u} d_{u,k} g_k(x)
# because e_k(x) <= max(0, e_k(x)) = g_k(x) and d_{u,k} > 0!!
# OMG!! READ THAT AGAIN!!
# Because d_{u,k} > 0 and e_k(x) <= relu(e_k(x)) = g_k(x) ALWAYS (even when e_k(x) < 0!),
# for ANY subset S_u subset D_u, sum_{k in S_u} d_{u,k} e_k(x) <= sum_{k in D_u} d_{u,k} g_k(x) ALWAYS!!
# Therefore M_u <= b_u - sum w_{u,m} t_m AND M_u <= sum_{k in S_u} d_{u,k} e_k(x) AND M_u >= 0
# IS A PROVABLY VALID LOWER BOUND ON Delta_u(x) FOR EVERY u SIMULTANEOUSLY!!
def solve_joint_delta_lp(weights_u, label):
    # weights_u >= 0 for clusters we want to push up
    active_u = [r for r in results if weights_u[r[0]] > 1e-9]
    n_m = len(active_u)
    n_var = 16 + n_g1 + n_m
    rows_A = []
    rows_b = []
    # Base: e1_w x - t <= -e1_b
    A0 = np.zeros((n_g1, n_var))
    A0[:, :16] = e1_exprs[:, 1:]
    A0[:, 16:16+n_g1] = -np.eye(n_g1)
    rows_A.append(A0)
    rows_b.append(-e1_exprs[:, 0])

    c = np.zeros(n_var)
    ext_A = np.zeros((2 * n_m, n_var))
    ext_b = np.zeros(2 * n_m)
    for idx, (u, cid, M_ind, S, _) in enumerate(active_u):
        ra = c2_zA[cid]
        # M_idx + sum (-ra[17+m]) t_m <= ra[0]
        ext_A[2*idx, 16:16+n_g1] = -ra[17:]
        ext_A[2*idx, 16+n_g1+idx] = 1.0
        ext_b[2*idx] = ra[0]
        # M_idx - sum_{k in S} d_k e_k(x) <= 0
        for gk in S:
            dw = c2_diff[cid, 17 + gk]
            ext_A[2*idx+1, :16] -= dw * e1_exprs[gk, 1:]
            ext_b[2*idx+1] += dw * e1_exprs[gk, 0]
        ext_A[2*idx+1, 16+n_g1+idx] = 1.0
        c[16+n_g1+idx] = -weights_u[u]
    rows_A.append(ext_A)
    rows_b.append(ext_b)
    A_ub = np.vstack(rows_A)
    b_ub = np.concatenate(rows_b)
    bnds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * (n_g1 + n_m)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    m_vals = res.x[16+n_g1:]
    print(f"Joint LP [{label}]: obj={-res.fun:.4f}, #active_M>1e-4={np.sum(m_vals>1e-4)}/{n_m}, sum(M)={m_vals.sum():.4f}")
    return np.clip(res.x[:16], -1.0, 1.0)

x_j_pos_sgn = solve_joint_delta_lp(np.maximum(sens_sgn_u, 0.0), "pos sens_sgn")
x_j_neg_sgn = solve_joint_delta_lp(np.maximum(-sens_sgn_u, 0.0), "neg sens_sgn")
x_j_abs     = solve_joint_delta_lp(sens_abs_u, "all sens_abs")
x_j_pos_dir = solve_joint_delta_lp(np.maximum(direct_u, 0.0), "pos direct")
x_j_neg_dir = solve_joint_delta_lp(np.maximum(-direct_u, 0.0), "neg direct")

# Also pick top 3 distinct individual high-impact LP witnesses (by_sgn[0], by_abs[0], by_dir[0])
cands2 = [
    x_j_pos_sgn,
    x_j_neg_sgn,
    x_j_abs,
    x_j_pos_dir,
    x_j_neg_dir,
    np.clip(by_sgn[0][4], -1.0, 1.0),
    np.clip(by_abs[0][4], -1.0, 1.0),
    np.clip(by_dir[0][4], -1.0, 1.0),
]
cands2 = np.array(cands2, dtype=np.float64)
np.save("/work/cand_x2.npy", cands2)
print("Saved 8 LP witnesses to /work/cand_x2.npy")
