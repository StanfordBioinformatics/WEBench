# WHY: Inspect how the 104 unmatched Layer-2 clusters connect to Layer 3 and Layer 4 (weights, signs, norms, and sensitivities) to build an LP/MILP over [-1, 1]^16 targeting large |y_A - y_B|.
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical -> L2 approx clusters -> L3 -> L4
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
c2_zA = [] # canonical Z2_A (scale=1)
c2_zB = [] # canonical Z2_B (scale=1)

for cid, members in enumerate(clusters2):
    # Pick first A member as reference (scale=1)
    a_mems = [m for m in members if m < nA2]
    b_mems = [m for m in members if m >= nA2]
    rA0 = all_Z2[a_mems[0]]
    rB0 = all_Z2[b_mems[0]]
    # Find mode ratio rB0 / rA0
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
c2_diff = c2_zA - c2_zB # >= 0 everywhere!
print(f"L2 clusters: total={n_c2}, unmatched={np.sum(c2_is_unmatched)}, min(c2_diff)={c2_diff.min():.3e}, max(c2_diff)={c2_diff.max():.6g}")

# Propagate L3 and L4 (identical in A and B under clusters2!)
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

# Cluster L3 kind-2 (exact)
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
print(f"L3 kind-2 unique clusters: {n_c3}")

# Build canonical L3 expressions C3 (n_c3 x n_v2) and effective output weights w_out_c3 (n_c3,) and direct w_out_c2 (n_c2,)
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

# Output expression in terms of [1, x, g1, g2_clusters, g3_clusters]
Y_direct = np.zeros(n_v2)
Y_direct[0] = W["A_b4"][0]
w_c3 = np.zeros(n_c3)
for i in range(256):
    w4 = W["A_W4"][0, i]
    if Z3_k["A"][i] == 1:
        Y_direct += w4 * Z3["A"][i]
    elif Z3_k["A"][i] == 2:
        w_c3[g3_id[i]] += w4 * s3_sc[i]

unm_c2 = np.where(c2_is_unmatched)[0]
mat_c2 = np.where(~c2_is_unmatched)[0]

print("\n=== Direct path from L2 clusters to Output (via L3 kind-1 units) ===")
print(f"  Direct weight on unmatched L2 clusters: nz={np.sum(np.abs(Y_direct[n_v + unm_c2]) > 1e-9)}/{len(unm_c2)}, "
      f"min={Y_direct[n_v + unm_c2].min():.6g}, max={Y_direct[n_v + unm_c2].max():.6g}, l1={np.sum(np.abs(Y_direct[n_v + unm_c2])):.6g}")
print(f"  Direct weight on matched L2 clusters:   nz={np.sum(np.abs(Y_direct[n_v + mat_c2]) > 1e-9)}/{len(mat_c2)}, "
      f"l1={np.sum(np.abs(Y_direct[n_v + mat_c2])):.6g}")

print("\n=== Structure of L3 clusters C3 (189 clusters) ===")
C3_unm = C3[:, n_v + unm_c2] # (189, 104)
C3_mat = C3[:, n_v + mat_c2] # (189, 96)
C3_g1  = C3[:, 17:n_v]       # (189, 181)
C3_x   = C3[:, 1:17]         # (189, 16)
print(f"  L3 clusters with nonzero weight on unmatched L2: {np.sum(np.max(np.abs(C3_unm), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on matched L2:   {np.sum(np.max(np.abs(C3_mat), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on g1:           {np.sum(np.max(np.abs(C3_g1), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on x:            {np.sum(np.max(np.abs(C3_x), axis=1) > 1e-9)}/{n_c3}")
print(f"  w_c3 (output weight on L3 clusters): nz={np.sum(np.abs(w_c3) > 1e-9)}/{n_c3}, "
      f"min={w_c3.min():.4g}, max={w_c3.max():.4g}, l1={np.sum(np.abs(w_c3)):.4g}")

# Check sign structure of C3_unm and C3_mat!
nnz_unm_per_l3 = np.sum(np.abs(C3_unm) > 1e-9, axis=1)
pos_unm_per_l3 = np.sum(C3_unm > 1e-9, axis=1)
neg_unm_per_l3 = np.sum(C3_unm < -1e-9, axis=1)
print(f"  Per L3 cluster: #nz unmatched L2: min={nnz_unm_per_l3.min()}, med={np.median(nnz_unm_per_l3):.1f}, max={nnz_unm_per_l3.max()}")
print(f"  Per L3 cluster: #pos unmatched L2: min={pos_unm_per_l3.min()}, med={np.median(pos_unm_per_l3):.1f}, max={pos_unm_per_l3.max()}")
print(f"  Per L3 cluster: #neg unmatched L2: min={neg_unm_per_l3.min()}, med={np.median(neg_unm_per_l3):.1f}, max={neg_unm_per_l3.max()}")

# Inspect individual L3 clusters: are some L3 clusters special (e.g. only depending on unmatched L2, or huge w_c3 * C3_unm)?
# Compute max possible L1 sensitivity of y to each unmatched L2 cluster c:
# If all L3 clusters were active (or worst-case sign):
# Linearized sensitivity if a subset of L3 clusters is active:
# First look at max_j |w_c3[j] * C3_unm[j, c]| and sum_j |w_c3[j] * C3_unm[j, c]|
sens_abs = np.abs(w_c3)[:, None] * np.abs(C3_unm) # (189, 104)
sens_signed_sum = (w_c3[:, None] * C3_unm).sum(axis=0) + Y_direct[n_v + unm_c2]
sens_abs_sum = sens_abs.sum(axis=0) + np.abs(Y_direct[n_v + unm_c2])
print("\n=== Sensitivity of output y to each unmatched L2 cluster (scaled by cluster's canonical Z2) ===")
print(f"  sum_j |w_c3[j] * C3_unm[j, c]| + |direct|: min={sens_abs_sum.min():.4g}, med={np.median(sens_abs_sum):.4g}, max={sens_abs_sum.max():.4g}")
print(f"  signed sum (if all L3 active):             min={sens_signed_sum.min():.4g}, med={np.median(sens_signed_sum):.4g}, max={sens_signed_sum.max():.4g}")

# Look at the top 10 L3 clusters by |w_c3| * ||C3_unm||_1!
l3_impact = np.abs(w_c3) * np.sum(np.abs(C3_unm), axis=1)
top_l3 = np.argsort(-l3_impact)
print("\nTop 10 L3 clusters by |w_c3| * ||C3_unm||_1:")
for j in top_l3[:10]:
    nz_u = np.sum(np.abs(C3_unm[j]) > 1e-9)
    nz_m = np.sum(np.abs(C3_mat[j]) > 1e-9)
    print(f"  L3[{j:3d}]: w_c3={w_c3[j]:9.4g}, b={C3[j,0]:9.4g}, nz_unm={nz_u:3d}, nz_mat={nz_m:2d}, "
          f"||C3_unm||_1={np.sum(np.abs(C3_unm[j])):9.4g}, impact={l3_impact[j]:9.4g}")

# Also inspect the L3 clusters with SMALLEST nz_unm or special structure (e.g. nz_mat == 0 or bias structure)!
special_l3 = [j for j in range(n_c3) if np.max(np.abs(C3_mat[j])) < 1e-9 or np.sum(C3_unm[j] > 1e-9) == 0 or np.sum(C3_unm[j] < -1e-9) == 0]
print(f"\nSpecial L3 clusters (no matched L2, or one-sided unmatched L2): {len(special_l3)}")
for j in special_l3[:15]:
    print(f"  L3[{j:3d}]: w_c3={w_c3[j]:9.4g}, b={C3[j,0]:9.4g}, pos_u={np.sum(C3_unm[j]>1e-9)}, neg_u={np.sum(C3_unm[j]<-1e-9)}, "
          f"pos_m={np.sum(C3_mat[j]>1e-9)}, neg_m={np.sum(C3_mat[j]<-1e-9)}, nz_g1={np.sum(np.abs(C3_g1[j])>1e-9)}, nz_x={np.sum(np.abs(C3_x[j])>1e-9)}")
