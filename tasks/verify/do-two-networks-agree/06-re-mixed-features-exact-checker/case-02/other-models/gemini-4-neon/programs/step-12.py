# WHY: Check LP bound tightening on exact activation regions A_c = {x in [-1,1]^16 : Z2_A[c](x) >= 0} and run a joint Delta MILP over [-1,1]^16 to prepare Pass 2 witnesses.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix
import itertools, time

t0 = time.time()

# Rebuild L1 canonical -> L2 clusters -> L3 -> L4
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
c2_diff = c2_zA - c2_zB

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
C3_unm = C3[:, n_v + unm_c2]
direct_u = Y_direct[n_v + unm_c2]
sens_abs_u = (np.abs(w_c3)[:, None] * np.abs(C3_unm)).sum(axis=0) + np.abs(direct_u)
sens_sgn_u = (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u

# Part 1: Inspect LP bounds on x and on all 181 e_m(x) over the exact activation region A_c = {x: Z2_A[c](x) >= 0}
# Pick cid=8 (top score_abs) and cid=106 (top score_sgn)
for test_cid in [8, 106]:
    ra = c2_zA[test_cid]
    A_ac = np.zeros((n_g1 + 1, 16 + n_g1))
    A_ac[:n_g1, :16] = e1_exprs[:, 1:]
    A_ac[:n_g1, 16:] = -np.eye(n_g1)
    A_ac[n_g1, 16:] = -ra[17:]
    b_ac = np.concatenate([-e1_exprs[:, 0], [ra[0]]])
    bnds_ac = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

    x_lo, x_hi = np.zeros(16), np.zeros(16)
    for d in range(16):
        c = np.zeros(16 + n_g1); c[d] = 1.0
        x_lo[d] = linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun
        c[d] = -1.0
        x_hi[d] = -linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun

    e_lo, e_hi = np.zeros(n_g1), np.zeros(n_g1)
    for m in range(n_g1):
        c = np.zeros(16 + n_g1); c[:16] = e1_exprs[m, 1:]
        e_lo[m] = e1_exprs[m, 0] + linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun
        c[:16] = -e1_exprs[m, 1:]
        e_hi[m] = e1_exprs[m, 0] - linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun

    n_dead = np.sum(e_hi <= 1e-9)
    n_act  = np.sum(e_lo >= -1e-9)
    n_amb  = n_g1 - n_dead - n_act
    print(f"Activation region A_{test_cid}: x_width min={np.min(x_hi-x_lo):.3f}, med={np.median(x_hi-x_lo):.3f}, max={np.max(x_hi-x_lo):.3f}")
    print(f"  L1 g1 status on A_{test_cid}: always_dead={n_dead}, always_active={n_act}, ambiguous={n_amb} (of {n_g1})")

# Part 2: Recompute exact Delta_c* quickly for the top individual witnesses + run a joint MILP over [-1,1]^16!
# To be fast, only run the exact subset LP on ALL 104 clusters (we know it takes 10s, let's save results to /work/l2_deltas.npz!)
n_lp = 16 + n_g1 + 1
A_base = np.zeros((n_g1, n_lp))
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:16+n_g1] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bnds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * (n_g1 + 1)
c_obj = np.zeros(n_lp); c_obj[-1] = -1.0

results = []
for u_idx, cid in enumerate(unm_c2):
    ra = c2_zA[cid]
    diff_g = np.where(c2_diff[cid, 17:] > 1e-11)[0]
    diff_w = c2_diff[cid, 17 + diff_g]
    row_zA = np.zeros(n_lp); row_zA[16:16+n_g1] = -ra[17:]; row_zA[-1] = 1.0
    best_M, best_x, best_S = -1.0, None, None
    for r_sz in range(1, len(diff_g) + 1):
        for comb in itertools.combinations(range(len(diff_g)), r_sz):
            S_g = [diff_g[j] for j in comb]
            S_w = [diff_w[j] for j in comb]
            row_diff = np.zeros(n_lp); b_diff = 0.0
            extra_rows = [row_zA]; extra_b = [ra[0]]
            for gk, dw in zip(S_g, S_w):
                row_diff[:16] -= dw * e1_exprs[gk, 1:]
                b_diff += dw * e1_exprs[gk, 0]
                r_pos = np.zeros(n_lp); r_pos[:16] = -e1_exprs[gk, 1:]
                extra_rows.append(r_pos); extra_b.append(e1_exprs[gk, 0])
            row_diff[-1] = 1.0
            extra_rows.append(row_diff); extra_b.append(b_diff)
            res = linprog(c_obj, A_ub=np.vstack([A_base, extra_rows]), b_ub=np.concatenate([b_base, extra_b]), bounds=bnds, method="highs")
            if res.success and (-res.fun) > best_M:
                best_M = -res.fun; best_x = res.x[:16].copy(); best_S = tuple(int(g) for g in S_g)
    results.append((u_idx, int(cid), best_M, best_S, best_x))

# Build joint MILP over [-1, 1]^16 for a subset of clusters with weights_u > 0
def solve_joint_delta_milp(weights_u, label, top_k=40, time_limit=8.0):
    # Pick top_k clusters by weights_u * Delta_c*
    scored = [(weights_u[r[0]] * r[2], r) for r in results if weights_u[r[0]] > 1e-9]
    scored.sort(key=lambda t: -t[0])
    chosen = [t[1] for t in scored[:top_k]]
    n_m = len(chosen)
    # Vars: [x (16), t (181), M (n_m), z (n_m)]
    n_var = 16 + n_g1 + 2 * n_m
    idx_M = 16 + n_g1
    idx_z = idx_M + n_m
    integrality = np.zeros(n_var, dtype=int)
    integrality[idx_z:] = 1
    lb = np.concatenate([np.full(16, -1.0), np.zeros(n_g1), np.zeros(n_m), np.zeros(n_m)])
    ub = np.concatenate([np.full(16,  1.0), np.array(u1), np.array([r[2] for r in chosen]), np.ones(n_m)])

    rows, cols, vals, rhs = [], [], [], []
    row_id = 0
    # 1. e1_w x - t <= -e1_b
    for m in range(n_g1):
        for d in range(16):
            if e1_exprs[m, 1+d] != 0:
                rows.append(row_id); cols.append(d); vals.append(e1_exprs[m, 1+d])
        rows.append(row_id); cols.append(16 + m); vals.append(-1.0)
        rhs.append(-e1_exprs[m, 0])
        row_id += 1

    c = np.zeros(n_var)
    for i, (u, cid, M_max, S, _) in enumerate(chosen):
        ra = c2_zA[cid]
        c[idx_M + i] = -weights_u[u]
        # M_i <= M_max * z_i  => M_i - M_max z_i <= 0
        rows += [row_id, row_id]; cols += [idx_M + i, idx_z + i]; vals += [1.0, -M_max]
        rhs.append(0.0); row_id += 1
        # M_i + sum (-ra[17+m]) t_m - BigM * (1 - z_i) <= ra[0]
        # => M_i + sum (-ra[17+m]) t_m + BigM * z_i <= ra[0] + BigM
        # Tight BigM: max possible sum (-ra[17+m]) u1[m] - ra[0]
        bigM1 = float(np.dot(-ra[17:], u1) - ra[0]) + 1.0
        rows.append(row_id); cols.append(idx_M + i); vals.append(1.0)
        for m in range(n_g1):
            w_m = -ra[17 + m]
            if w_m != 0:
                rows.append(row_id); cols.append(16 + m); vals.append(w_m)
        rows.append(row_id); cols.append(idx_z + i); vals.append(bigM1)
        rhs.append(ra[0] + bigM1); row_id += 1
        # M_i - sum_{k in S} d_k e_k(x) + bigM2 * z_i <= bigM2
        # Tight bigM2: max possible -(sum_{k in S} d_k e_k(x)) over [-1,1]^16
        w_s = np.zeros(16); b_s = 0.0
        for gk in S:
            dw = c2_diff[cid, 17 + gk]
            w_s += dw * e1_exprs[gk, 1:]
            b_s += dw * e1_exprs[gk, 0]
        min_lin = b_s - np.sum(np.abs(w_s))
        bigM2 = max(0.0, -min_lin) + 1.0
        rows.append(row_id); cols.append(idx_M + i); vals.append(1.0)
        for d in range(16):
            if w_s[d] != 0:
                rows.append(row_id); cols.append(d); vals.append(-w_s[d])
        rows.append(row_id); cols.append(idx_z + i); vals.append(bigM2)
        rhs.append(b_s + bigM2); row_id += 1

    A_sp = csc_matrix((vals, (rows, cols)), shape=(row_id, n_var))
    res = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A_sp, -np.inf, np.array(rhs)),
               options={"time_limit": time_limit})
    if res.x is None:
        print(f"Joint MILP [{label}]: no feasible solution ({res.message})")
        return None
    m_vals = res.x[idx_M:idx_z]
    print(f"Joint MILP [{label}]: status={res.status} obj={-res.fun:.4f}, #active={np.sum(m_vals>1e-4)}/{n_m}, sum_M={m_vals.sum():.4f}")
    return np.clip(res.x[:16], -1.0, 1.0)

x_m_pos = solve_joint_delta_milp(np.maximum(sens_sgn_u, 0.0), "pos sens_sgn", top_k=35, time_limit=8.0)
x_m_neg = solve_joint_delta_milp(np.maximum(-sens_sgn_u, 0.0), "neg sens_sgn", top_k=35, time_limit=8.0)
x_m_abs = solve_joint_delta_milp(sens_abs_u, "all sens_abs", top_k=35, time_limit=8.0)

by_abs = sorted(results, key=lambda t: -(t[2] * sens_abs_u[t[0]]))
by_sgn = sorted(results, key=lambda t: -(t[2] * abs(sens_sgn_u[t[0]])))

cands2 = [
    x_m_pos,
    x_m_neg,
    x_m_abs,
    np.clip(by_sgn[0][4], -1.0, 1.0), # cid=106
    np.clip(by_sgn[1][4], -1.0, 1.0), # cid=42
    np.clip(by_abs[0][4], -1.0, 1.0), # cid=8
    np.clip(by_abs[1][4], -1.0, 1.0), # cid=185
    np.clip(by_abs[2][4], -1.0, 1.0), # cid=92
]
cands2 = np.array([x for x in cands2 if x is not None], dtype=np.float64)
np.save("/work/cand_x2.npy", cands2)
print(f"Saved {len(cands2)} LP/MILP witnesses to /work/cand_x2.npy (total time={time.time()-t0:.2f}s)")
