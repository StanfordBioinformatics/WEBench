# WHY: Check L4 alignment under approx L2/L3 grouping and solve exact LPs over [-1, 1]^16 for the true upper bounds of the all-negative-g1 Layer-2 units.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog

# Rebuild L1 canonical -> Z2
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
    net0, i0 = members[0][0], members[0][1]
    e1_exprs.append(Z1[net0][i0].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs) # (181, 17): [b, w_0..w_15]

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

# 1. Check L4 output match under approx L2 + L3 grouping!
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

g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters2):
    r0 = all_Z2[members[0]]
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask]/r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

n_v2 = n_v + len(clusters2)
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
v2_lo = np.concatenate([v_lo, np.zeros(len(clusters2))])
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

# Group L3 kind-2
idxA3 = np.where(Z3_k["A"] == 2)[0]
idxB3 = np.where(Z3_k["B"] == 2)[0]
all_Z3 = np.vstack([Z3["A"][idxA3], Z3["B"][idxB3]])
all_N3 = all_Z3 / np.linalg.norm(all_Z3, axis=1, keepdims=True)
sim3 = all_N3 @ all_N3.T
nA3 = len(idxA3)
vis3 = np.zeros(len(all_Z3), dtype=bool)
clusters3 = []
for u in range(len(all_Z3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)

g3_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s3_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters3):
    r0 = all_Z3[members[0]]
    for m in members:
        rm = all_Z3[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask]/r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA3:
            g3_app["A"][idxA3[m]] = cid
            s3_app["A"][idxA3[m]] = ratio
        else:
            g3_app["B"][idxB3[m - nA3]] = cid
            s3_app["B"][idxB3[m - nA3]] = ratio

n_v3 = n_v2 + len(clusters3)
Y = {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v3), dtype=np.float64)
    for i in range(256):
        if Z3_k[net][i] == 1: M[i, :n_v2] = Z3[net][i]
        elif Z3_k[net][i] == 2: M[i, n_v2 + g3_app[net][i]] = s3_app[net][i]
    Y[net] = (W[f"{net}_W4"] @ M)[0]
    Y[net][0] += W[f"{net}_b4"][0]

y_diff = Y["A"] - Y["B"]
print(f"L4 output max abs diff under approx L2/L3 grouping: {np.max(np.abs(y_diff)):.6e}")
nz_y = np.where(np.abs(y_diff) > 1e-9)[0]
print(f"L4 differing coeffs: {len(nz_y)}")

# 2. Identify ALL all-negative-g1 units in L2 (in A and B)!
all_neg_A = [i for i in idxA if np.max(np.abs(Z2["A"][i, 1:17])) < 1e-12 and np.all(Z2["A"][i, 17:] <= 1e-12)]
all_neg_B = [i for i in idxB if np.max(np.abs(Z2["B"][i, 1:17])) < 1e-12 and np.all(Z2["B"][i, 17:] <= 1e-12)]
print(f"\nAll-negative-g1 L2 kind-2 units: A={len(all_neg_A)}, B={len(all_neg_B)}")

# Check how many of all_neg_A are matched vs unmatched!
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
best_sim_A = (NA @ NB.T).max(axis=1)
matched_set = set(idxA[best_sim_A > 1 - 1e-12])
print(f"  of all_neg_A: matched={sum(i in matched_set for i in all_neg_A)}, unmatched={sum(i not in matched_set for i in all_neg_A)}")

# 3. Solve EXACT LP over [-1, 1]^16 for each all_neg_A (and B) unit!
# Variables: [x_0..x_15, t_0..t_180] (197 vars)
# Constraints: e1_w @ x - t <= -e1_b,  -1 <= x <= 1,  t >= 0
# Objective: minimize sum_k (-Z2[i, 17+k]) * t_k
A_ub = np.zeros((n_g1, 16 + n_g1), dtype=np.float64)
A_ub[:, :16] = e1_exprs[:, 1:]
A_ub[:, 16:] = -np.eye(n_g1)
b_ub = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

max_vals_A = []
opt_xs = []
for i in all_neg_A:
    c = np.zeros(16 + n_g1)
    c[16:] = -Z2["A"][i, 17:] # all >= 0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success
    max_z = Z2["A"][i, 0] - res.fun
    max_vals_A.append((i, i in matched_set, Z2["A"][i, 0], max_z, res.x[:16]))

max_vals_A.sort(key=lambda t: -t[3])
print(f"\nExact LP max_{{x in [-1,1]^16}} Z2_A[i](x) over all {len(all_neg_A)} all-neg units:")
n_pos = sum(1 for t in max_vals_A if t[3] > 1e-9)
n_neg = sum(1 for t in max_vals_A if t[3] <= -1e-9)
n_zero = len(max_vals_A) - n_pos - n_neg
print(f"  strictly > 0: {n_pos}, ~0: {n_zero}, strictly < 0: {n_neg}")
print("  Top 15 largest max_z:")
for i, m, b, mz, xopt in max_vals_A[:15]:
    print(f"    A[{i:3d}] matched={str(m):5s} b={b:8.3g} exact_max_Z2={mz:12.6g}  x*[:4]={np.round(xopt[:4], 4)}")
print("  Bottom 5 smallest max_z:")
for i, m, b, mz, xopt in max_vals_A[-5:]:
    print(f"    A[{i:3d}] matched={str(m):5s} b={b:8.3g} exact_max_Z2={mz:12.6g}")

# Also solve for B's all_neg units!
max_vals_B = []
for i in all_neg_B:
    c = np.zeros(16 + n_g1)
    c[16:] = -Z2["B"][i, 17:]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success
    max_z = Z2["B"][i, 0] - res.fun
    max_vals_B.append((i, Z2["B"][i, 0], max_z, res.x[:16]))
max_vals_B.sort(key=lambda t: -t[2])
n_pos_B = sum(1 for t in max_vals_B if t[2] > 1e-9)
print(f"\nExact LP max_{{x in [-1,1]^16}} Z2_B[i](x) over all {len(all_neg_B)} all-neg B units:")
print(f"  strictly > 0: {n_pos_B}, <= 0: {len(all_neg_B) - n_pos_B}")
print("  Top 5 largest max_z in B:")
for i, b, mz, xopt in max_vals_B[:5]:
    print(f"    B[{i:3d}] b={b:8.3g} exact_max_Z2={mz:12.6g}")
