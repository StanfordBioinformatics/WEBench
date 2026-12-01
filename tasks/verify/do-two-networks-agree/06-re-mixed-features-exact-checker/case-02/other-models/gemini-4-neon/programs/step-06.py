# WHY: Analyze the full structure of L1, L2 (matched vs unmatched), L3, and L4 expressions to understand how A and B are constructed and where they differ.
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical -> Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, lo1 = [], []
e1_exprs = []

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
    lo1.append(float(members[0][3]))
    # Store first member's exact expression as float vector [b, w0..w15]
    net0, i0 = members[0][0], members[0][1]
    e1_exprs.append(Z1[net0][i0].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs) # (181, 17)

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

# Inspect signs of entries of Z2_A rows for matched vs unmatched kind-2 units!
idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

print("=== Structure of Z2_A kind-2 rows ===")
for label, mask in [("MATCHED (sim>1-1e-12)", best_sim_A > 1-1e-12), ("UNMATCHED", best_sim_A <= 1-1e-12)]:
    sub = Z2["A"][idxA[mask]]
    b_pos = np.sum(sub[:, 0] > 0)
    x_nz = np.sum(np.max(np.abs(sub[:, 1:17]), axis=1) > 1e-12)
    g_pos_cnt = np.sum(sub[:, 17:] > 1e-12, axis=1)
    g_neg_cnt = np.sum(sub[:, 17:] < -1e-12, axis=1)
    lo_sub = Z2_lo["A"][idxA[mask]]
    hi_sub = Z2_hi["A"][idxA[mask]]
    print(f"{label} (n={len(sub)}):")
    print(f"  bias > 0: {b_pos}/{len(sub)}, nonzero x-coeffs: {x_nz}/{len(sub)}")
    print(f"  # pos g1 coeffs: min={g_pos_cnt.min()}, med={np.median(g_pos_cnt):.1f}, max={g_pos_cnt.max()}")
    print(f"  # neg g1 coeffs: min={g_neg_cnt.min()}, med={np.median(g_neg_cnt):.1f}, max={g_neg_cnt.max()}")
    print(f"  hi/(-lo) ratio: min={(hi_sub/(-lo_sub)).min():.4f}, med={np.median(hi_sub/(-lo_sub)):.4f}, max={(hi_sub/(-lo_sub)).max():.4f}")

# Print a couple of matched and unmatched Z2_A rows (const, x-part, #pos/#neg g1)
print("\nSample MATCHED Z2_A rows:")
for pos_a in np.where(best_sim_A > 1-1e-12)[0][:5]:
    ia = idxA[pos_a]
    r = Z2["A"][ia]
    print(f"  A[{ia:3d}]: b={r[0]:8.3g}, x_norm={np.linalg.norm(r[1:17]):8.3g}, "
          f"g1_pos={np.sum(r[17:]>1e-12)}, g1_neg={np.sum(r[17:]<-1e-12)}, lo={Z2_lo['A'][ia]:.3g}, hi={Z2_hi['A'][ia]:.3g}")

print("\nSample UNMATCHED Z2_A rows:")
for pos_a in np.where(best_sim_A <= 1-1e-12)[0][:5]:
    ia = idxA[pos_a]
    r = Z2["A"][ia]
    print(f"  A[{ia:3d}]: b={r[0]:8.3g}, x_norm={np.linalg.norm(r[1:17]):8.3g}, "
          f"g1_pos={np.sum(r[17:]>1e-12)}, g1_neg={np.sum(r[17:]<-1e-12)}, lo={Z2_lo['A'][ia]:.3g}, hi={Z2_hi['A'][ia]:.3g}")

# NOW: What if we FORCE-GROUP the ~0.999 cosine pairs at Layer 2 (pretending they are equal) and check Layer 3 and Output?!
# This tells us immediately whether A and B have the SAME Layer 3 & 4 wiring up to those L2 differences!
# Cluster all L2 kind-2 units (A and B) by cosine similarity > 0.99
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters.append(members)
print(f"\nApproximate (cos>0.99) L2 kind-2 clusters: {len(clusters)}")
in_both_c = sum(1 for c in clusters if np.any(c < nA2) and np.any(c >= nA2))
only_a_c = sum(1 for c in clusters if np.all(c < nA2))
only_b_c = sum(1 for c in clusters if np.all(c >= nA2))
print(f"  in_both={in_both_c}, only_A={only_a_c}, only_B={only_b_c}")

# Assign approximate L2 group and exact mode ratio to first member in cluster
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters):
    m0 = members[0]
    r0 = all_Z2[m0]
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

# Propagate through L3 under this approximate L2 grouping!
n_v2 = n_v + len(clusters)
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

# Bounds on Z3
u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters]
v2_lo = np.concatenate([v_lo, np.zeros(len(clusters))])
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
    print(f"L3 (under approx L2 groups) {net}: kind0={np.sum(k==0)}, kind1={np.sum(k==1)}, kind2={np.sum(k==2)}")

# Compare L3 kind-2 rows between A and B!
idxA3 = np.where(Z3_k["A"] == 2)[0]
idxB3 = np.where(Z3_k["B"] == 2)[0]
NA3 = Z3["A"][idxA3] / np.linalg.norm(Z3["A"][idxA3], axis=1, keepdims=True)
NB3 = Z3["B"][idxB3] / np.linalg.norm(Z3["B"][idxB3], axis=1, keepdims=True)
sim3 = NA3 @ NB3.T
best3 = sim3.max(axis=1)
print(f"L3 A->B cos sim (under approx L2): exact(>1-1e-12)={np.sum(best3>1-1e-12)}/{len(idxA3)}, "
      f">0.999={np.sum(best3>0.999)}, min={best3.min():.8f}")

# Check exact matches in L3! And if L3 matches, check L4!
best3_j = sim3.argmax(axis=1)
unm3 = np.where(best3 <= 1 - 1e-12)[0]
print(f"L3 unmatched count (under approx L2): {len(unm3)}")
for p in unm3[:5]:
    ia, ib = idxA3[p], idxB3[best3_j[p]]
    ra, rb = Z3["A"][ia], Z3["B"][ib]
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(ra[mask]/rb[mask], 10), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-8)[0]
    print(f"  L3 A[{ia}] vs {ratio:g}*B[{ib}]: cos={best3[p]:.8f}, nz_diff={len(nz)}, max_diff={np.max(np.abs(diff)):.6g}")
