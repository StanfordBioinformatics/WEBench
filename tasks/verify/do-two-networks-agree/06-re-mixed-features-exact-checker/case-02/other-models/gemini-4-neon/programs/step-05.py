# WHY: Inspect the exact structure of the Layer-2 residuals between A and B (and check kind-0/kind-1 and Layer-3 alignment).
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical exact -> float64 Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1 = {}
group1_order = []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1 = []
lo1 = []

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
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0

n_v = 17 + n_g1
H1 = {}
Z2 = {}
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
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

# Inspect details of ALL unmatched A kind-2 units
diff_col_counts = {}
sign_stats = {"all_pos": 0, "all_neg": 0, "mixed": 0}
num_nz_hist = {}
sample_details = []

for pos_a in range(len(idxA)):
    if best_sim_A[pos_a] > 1 - 1e-12:
        continue
    ia = idxA[pos_a]
    ib = idxB[best_j_A[pos_a]]
    ra = Z2["A"][ia]
    rb = Z2["B"][ib]
    # Find exact ratio using median of ratios on large matching entries
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    ratios = ra[mask] / rb[mask]
    # Pick mode ratio (rounded)
    vals_r, cnts_r = np.unique(np.round(ratios, 12), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-11)[0]
    num_nz_hist[len(nz)] = num_nz_hist.get(len(nz), 0) + 1
    for c in nz:
        diff_col_counts[int(c)] = diff_col_counts.get(int(c), 0) + 1
    if np.all(diff[nz] > 0): sign_stats["all_pos"] += 1
    elif np.all(diff[nz] < 0): sign_stats["all_neg"] += 1
    else: sign_stats["mixed"] += 1
    if len(sample_details) < 10:
        sample_details.append((ia, ib, ratio, nz, ra[nz], (ratio*rb)[nz], diff[nz], Z2_lo["A"][ia], Z2_hi["A"][ia]))

print("Unmatched A kind-2 count:", sum(num_nz_hist.values()))
print("Histogram of # differing cols per unmatched unit:", sorted(num_nz_hist.items()))
print("Sign stats of (ra - ratio*rb):", sign_stats)
print(f"Total distinct differing columns across all unmatched units: {len(diff_col_counts)} (min col={min(diff_col_counts)}, max col={max(diff_col_counts)})")
print("Top 15 most frequent differing cols:", sorted(diff_col_counts.items(), key=lambda x: -x[1])[:15])

print("\nDetailed look at 10 unmatched units:")
for ia, ib, ratio, nz, r_a, r_b, d, lo_a, hi_a in sample_details:
    print(f"  A[{ia:3d}] vs {ratio:g}*B[{ib:3d}] (lo={lo_a:.3g}, hi={hi_a:.3g}):")
    for c, va, vb, dv in zip(nz, r_a, r_b, d):
        print(f"    col {c:3d} (g1[{c-17:3d}]): A={va:12.6g}, r*B={vb:12.6g}, diff={dv:12.6g}")

# Also check if EVERY A kind-2 unit has a distinct/shared B kind-2 match, and vice versa!
best_sim_B = sim.max(axis=0)
print(f"\nReverse B->A kind-2 cosine sim: min={best_sim_B.min():.8f}, >1-1e-12: {np.sum(best_sim_B > 1-1e-12)}/{len(idxB)}")

# Check L2 kind-0 and kind-1 units!
print("\nL2 A kind0:", [(int(i), round(Z2_lo['A'][i], 3), round(Z2_hi['A'][i], 3)) for i in np.where(Z2_k['A']==0)[0]])
print("L2 B kind0:", [(int(i), round(Z2_lo['B'][i], 3), round(Z2_hi['B'][i], 3)) for i in np.where(Z2_k['B']==0)[0]])
print("L2 A kind1:", [(int(i), round(Z2_lo['A'][i], 3), round(Z2_hi['A'][i], 3)) for i in np.where(Z2_k['A']==1)[0]])
print("L2 B kind1:", [(int(i), round(Z2_lo['B'][i], 3), round(Z2_hi['B'][i], 3)) for i in np.where(Z2_k['B']==1)[0]])
