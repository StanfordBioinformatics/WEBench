# WHY: Use exact LPs over [-1, 1]^16 to test whether unmatched L2 units can activate simultaneously with their differing g[1,k] features, and save LP witness points for EXECUTE.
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

# Match L2 kind-2 units A <-> B
idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

# Deduplicate unmatched A units (some are positive multiples of each other in A)
unmatched_clusters = {}
for pos_a in range(len(idxA)):
    if best_sim_A[pos_a] > 1 - 1e-12:
        continue
    ia = idxA[pos_a]
    ib = idxB[best_j_A[pos_a]]
    ra = Z2["A"][ia]
    rb = Z2["B"][ib]
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(ra[mask]/rb[mask], 10), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-11)[0]
    # Canonical key for cluster (normalize ra by ra[0])
    key = tuple(np.round(ra / ra[0], 8))
    if key not in unmatched_clusters:
        unmatched_clusters[key] = (ia, ib, ratio, nz - 17, diff[nz], ra)

print(f"Unique unmatched L2 clusters: {len(unmatched_clusters)}")

# Base LP matrices: variables [x_0..x_15, t_0..t_180]
A_base = np.zeros((n_g1, 16 + n_g1), dtype=np.float64)
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

# For each unmatched cluster, first check exact max Z2_A, then for each k in diff_g1_cols,
# maximize e_k(x) subject to Z2_A(x) >= 0 (i.e. sum w_m t_m <= b_i)!
pos_diff_hits = []
dead_unmatched = 0
alive_but_no_diff = 0
witnesses = []

for cid, (ia, ib, ratio, diff_g, diff_w, ra) in enumerate(unmatched_clusters.values()):
    # Check max Z2_A
    c0 = np.zeros(16 + n_g1)
    c0[16:] = -ra[17:]
    res0 = linprog(c0, A_ub=A_base, b_ub=b_base, bounds=bounds, method="highs")
    max_z = ra[0] - res0.fun
    if max_z <= 1e-9:
        dead_unmatched += 1
        continue
    # Add constraint: sum (-ra[17+m]) * t_m <= ra[0] - 0.1 * max_z (so Z2_A >= 0.1 * max_z > 0!)
    A_ext = np.vstack([A_base, np.concatenate([np.zeros(16), -ra[17:]])])
    b_ext = np.concatenate([b_base, [ra[0] - 0.1 * max_z]])
    best_e = -1e9
    best_delta = 0.0
    best_x = None
    best_k = None
    for gk, dw in zip(diff_g, diff_w):
        # Maximize e1_exprs[gk, 0] + e1_exprs[gk, 1:] @ x
        c = np.zeros(16 + n_g1)
        c[:16] = -e1_exprs[gk, 1:]
        res = linprog(c, A_ub=A_ext, b_ub=b_ext, bounds=bounds, method="highs")
        if res.success:
            ek_val = e1_exprs[gk, 0] - res.fun
            if ek_val > 0:
                # Lower bound on relu(Z2_A) - r*relu(Z2_B) is min(0.1*max_z, dw * ek_val)
                delta = min(0.1 * max_z, dw * ek_val)
                if delta > best_delta:
                    best_delta = delta
                    best_e = ek_val
                    best_x = res.x[:16].copy()
                    best_k = int(gk)
    if best_delta > 0:
        pos_diff_hits.append((ia, ib, max_z, best_k, best_e, best_delta, best_x))
    else:
        alive_but_no_diff += 1

print(f"\nAcross {len(unmatched_clusters)} unmatched L2 clusters:")
print(f"  dead (max Z2_A <= 0): {dead_unmatched}")
print(f"  alive AND diff_g active simultaneously (provable Z2_A != r*Z2_B while Z2_A > 0): {len(pos_diff_hits)}")
print(f"  alive but diff_g <= 0 when Z2_A >= 0.1*max_z: {alive_but_no_diff}")

pos_diff_hits.sort(key=lambda t: -t[5])
print("\nTop 15 provable active-difference hits (at Z2_A >= 0.1*max_z):")
for ia, ib, mz, bk, be, bd, bx in pos_diff_hits[:15]:
    print(f"  A[{ia:3d}] vs B[{ib:3d}]: max_Z2_A={mz:8.3f}, g1[{bk:3d}]={be:8.4f}, provable_L2_diff>={bd:8.4f}")

# Also solve ONE LP maximizing the AVERAGE normalized Z2_A(x) over ALL 104 unmatched clusters!
# That finds a point where as many unmatched clusters as possible are simultaneously active!
c_sum = np.zeros(16 + n_g1)
for ia, ib, ratio, diff_g, diff_w, ra in unmatched_clusters.values():
    c_sum[16:] += (-ra[17:]) / ra[0]
res_sum = linprog(c_sum, A_ub=A_base, b_ub=b_base, bounds=bounds, method="highs")
print(f"\nJoint LP minimizing sum_c (1 - Z2_A[c]/b_c) over all {len(unmatched_clusters)} unmatched clusters:")
print(f"  success={res_sum.success}, avg(Z2_A[c]/b_c)={1.0 - res_sum.fun / len(unmatched_clusters):.6f}")
x_joint = res_sum.x[:16]
print(f"  x_joint = {np.round(x_joint, 6)}")

# Also maximize sum_c (Z2_A[c] - r*Z2_B[c])? No, maximize joint Z2_A + several individual LP optima!
# Save 8 diverse LP witness points (clipped to [-1, 1]) to /work/cand_x.npy for EXECUTE!
cands = [np.clip(x_joint, -1.0, 1.0)]
for item in pos_diff_hits[:7]:
    cands.append(np.clip(item[6], -1.0, 1.0))
cands = np.array(cands, dtype=np.float64)
np.save("/work/cand_x.npy", cands)
print(f"Saved {len(cands)} LP witness points to /work/cand_x.npy")
