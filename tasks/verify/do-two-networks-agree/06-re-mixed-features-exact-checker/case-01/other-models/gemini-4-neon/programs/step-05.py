# WHY: Inspect the Layer 1 groups appearing in Layer 2 mismatches and verify raw weight calculations on concrete mismatched Layer 2 unit pairs to determine the cause of the Layer 2 discrepancies.
import math
from fractions import Fraction
import numpy as np

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

# Rebuild Layer 1 exact expressions
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_pre = {"A": [], "B": []}
l1_bounds = {"A": [], "B": []}
l1_kind = {"A": [], "B": []}
canon_to_gid = {}
gid_to_canon = {}
gid_to_units = {}
gid_to_bounds = {}

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW = 1 << (s1 - Ws)
    mb = 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        l1_pre[net].append(vec)
        rad = sum(abs(v) for v in vec[1:])
        lo, hi = vec[0] - rad, vec[0] + rad
        l1_bounds[net].append((Fraction(lo, 1 << s1), Fraction(hi, 1 << s1)))
        if hi <= 0:
            l1_kind[net].append((0, -1, 0))
        elif lo >= 0:
            l1_kind[net].append((1, -1, 0))
        else:
            canon, gscale = canonical_ray_int(vec)
            if canon not in canon_to_gid:
                gid = len(canon_to_gid)
                canon_to_gid[canon] = gid
                gid_to_canon[gid] = canon
                gid_to_units[gid] = {"A": [], "B": []}
                gid_to_bounds[gid] = (Fraction(lo // gscale, 1 << s1), Fraction(hi // gscale, 1 << s1))
            gid = canon_to_gid[canon]
            gid_to_units[gid][net].append((i, gscale))
            l1_kind[net].append((2, gid, gscale))

# Compute exact Layer 2 pre-activations as Fraction arrays of shape (256, 17 + 180)
n_g1 = len(canon_to_gid)
n_v2 = 17 + n_g1
L2 = {"A": np.zeros((256, n_v2), dtype=object), "B": np.zeros((256, n_v2), dtype=object)}
for net in ["A", "B"]:
    L2[net][:, :] = Fraction(0)
    W2 = W[f"{net}_W2"]
    b2 = W[f"{net}_b2"]
    for i in range(256):
        L2[net][i, 0] = Fraction(float(b2[i]))
        for j in range(256):
            w = W2[i, j]
            if w == 0.0:
                continue
            wf = Fraction(float(w))
            k, gid, gs = l1_kind[net][j]
            if k == 0:
                continue
            elif k == 1:
                vec = l1_pre[net][j]
                for c in range(17):
                    if vec[c]:
                        L2[net][i, c] += wf * Fraction(vec[c], 1 << s1)
            else:
                L2[net][i, 17 + gid] += wf * gs

# Now check A[185] vs B[207] specifically!
print("=== Inspecting A_L2[185] vs B_L2[207] ===")
vA = L2["A"][185]
vB = L2["B"][207]
for c in range(n_v2):
    d = vA[c] - Fraction(1, 4) * vB[c]
    if d != 0:
        name = "1" if c == 0 else (f"x_{c-1}" if c < 17 else f"g[1,{c-17}]")
        print(f"  col {c} ({name}): A={vA[c]}, B={vB[c]}, A - 0.25*B = {d}")

# Inspect g[1,23] and g[1,51]!
for gid in [23, 51, 5, 15]:
    print(f"\n=== Layer 1 group g[1,{gid}] ===")
    print("  canon / 2^s1:", [float(Fraction(v, 1 << s1)) for v in gid_to_canon[gid]])
    print("  bounds (lo, hi):", [float(x) for x in gid_to_bounds[gid]])
    print("  units in A:", gid_to_units[gid]["A"])
    print("  units in B:", gid_to_units[gid]["B"])
    # Check raw W2 weights for A[185] and B[207] on these units
    for net, row in [("A", 185), ("B", 207)]:
        contribs = [(u, gs, float(W[f"{net}_W2"][row, u]), float(W[f"{net}_W2"][row, u] * gs)) for u, gs in gid_to_units[gid][net]]
        print(f"  raw W2[{net}[{row}]] contribs from g[1,{gid}]: {contribs}")

# Collect ALL Layer 1 gids that ever appear in ANY mismatch between matched L2 units!
A_f = np.array([[float(x) for x in row] for row in L2["A"]])
B_f = np.array([[float(x) for x in row] for row in L2["B"]])
cos = (A_f @ B_f.T) / (np.linalg.norm(A_f, axis=1, keepdims=True) @ np.linalg.norm(B_f, axis=1, keepdims=True).T + 1e-30)
best_B = np.argmax(cos, axis=1)

diff_gids = set()
diff_signs = {"pos": 0, "neg": 0, "mixed": 0, "other_vars": 0}
for i in range(256):
    j = best_B[i]
    # find ratio on constant or largest x/g coord
    k_max = max(range(n_v2), key=lambda c: abs(L2["A"][i, c]))
    if L2["B"][j, k_max] == 0:
        continue
    r = L2["A"][i, k_max] / L2["B"][j, k_max]
    diffs = [(c, L2["A"][i, c] - r * L2["B"][j, c]) for c in range(n_v2) if L2["A"][i, c] - r * L2["B"][j, c] != 0]
    if not diffs:
        continue
    if any(c < 17 for c, _ in diffs):
        diff_signs["other_vars"] += 1
        continue
    pos = all(d > 0 for _, d in diffs)
    neg = all(d < 0 for _, d in diffs)
    if pos:
        diff_signs["pos"] += 1
    elif neg:
        diff_signs["neg"] += 1
    else:
        diff_signs["mixed"] += 1
    for c, d in diffs:
        diff_gids.add(c - 17)

print(f"\nDiff sign summary across non-exact matched L2 pairs: {diff_signs}")
print(f"Total distinct g[1,k] appearing in pure-g1 diffs: {len(diff_gids)} out of {n_g1}")
print("Sorted diff_gids:", sorted(diff_gids))

# Check properties of diff_gids vs non-diff_gids!
diff_his = [float(gid_to_bounds[g][1]) for g in diff_gids]
nondiff_his = [float(gid_to_bounds[g][1]) for g in range(n_g1) if g not in diff_gids]
diff_los = [float(gid_to_bounds[g][0]) for g in diff_gids]
nondiff_los = [float(gid_to_bounds[g][0]) for g in range(n_g1) if g not in diff_gids]
print(f"diff_gids:    lo in [{min(diff_los):.4g}, {max(diff_los):.4g}], hi in [{min(diff_his):.4g}, {max(diff_his):.4g}]")
print(f"nondiff_gids: lo in [{min(nondiff_los):.4g}, {max(nondiff_los):.4g}], hi in [{min(nondiff_his):.4g}, {max(nondiff_his):.4g}]")

# Check multiplicities in A and B for diff_gids vs non-diff_gids!
diff_mult = [(len(gid_to_units[g]["A"]), len(gid_to_units[g]["B"])) for g in sorted(diff_gids)]
nondiff_mult = [(len(gid_to_units[g]["A"]), len(gid_to_units[g]["B"])) for g in range(n_g1) if g not in diff_gids]
from collections import Counter
print("diff_gids (nA, nB) counts:", Counter(diff_mult))
print("nondiff_gids (nA, nB) counts:", Counter(nondiff_mult))
