# WHY: Determine the exact structural relationship between A and B across Layers 2, 3, and 4 by pairing the 112 unmatched Layer 2 groups and inspecting all discrepancies at Layers 2, 3, and 4 purely in weight space.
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

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
var_names = ["1"] + [f"x_{i}" for i in range(16)]
u_int = [0] * 17
u_shift = 0
n_vars = 17

s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                col = n_vars
                n_vars += 1
                var_names.append(f"g[1,{gid}]")
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new

# Build Layer 2 pre-activations
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
bounds2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        bounds2[net].append((lo, hi, bsh))
        if hi <= 0:
            kind2[net].append(0)
        elif lo >= 0:
            kind2[net].append(1)
        else:
            kind2[net].append(2)

# Group Layer 2 kind-2 units separately within A and within B
def group_within(net):
    c2g = {}
    g_list = []
    u_to_g = {}
    for i in range(256):
        if kind2[net][i] != 2:
            continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u_to_g[i] = (gid, gs)
    return c2g, g_list, u_to_g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")
print(f"Layer 2 kind-2 groups: |A|={len(gA)}, |B|={len(gB)}")

# Match gA and gB! First exact matches, then cosine similarity on remaining 112 vs 112
exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]
print(f"Exact L2 kind-2 matches: {len(exact_pairs)}, unmatched_A={len(unmatched_A)}, unmatched_B={len(unmatched_B)}")

# Match unmatched_A and unmatched_B by cosine similarity
A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)

# Check if pairing is a clean 1-to-1 bijection!
best_b_idx = np.argmax(cos_unm, axis=1)
best_a_idx = np.argmax(cos_unm, axis=0)
bijection = all(best_a_idx[best_b_idx[k]] == k for k in range(len(unmatched_A)))
min_match_cos = min(cos_unm[k, best_b_idx[k]] for k in range(len(unmatched_A)))
# Second-best cosine
second_best = []
for k in range(len(unmatched_A)):
    row = np.sort(cos_unm[k])
    second_best.append(row[-2])
print(f"Unmatched 112 vs 112 is 1-to-1 bijection: {bijection}, min_match_cos={min_match_cos:.8f}, max_2nd_cos={max(second_best):.8f}")

# Inspect exact vector differences for all 112 pairs!
# Normalize both by matching their constant term (col 0) or first x term!
pair_ratios = []
diff_stats = []
for k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b_idx[k]]
    vA = gA[ga][0]
    vB = gB[gb][0]
    # Find ratio on cols 0..16 (constant and x)
    ratios_0_16 = set()
    for c in range(17):
        if vA[c] != 0 or vB[c] != 0:
            if vB[c] == 0:
                ratios_0_16.add(None)
            else:
                ratios_0_16.add(Fraction(vA[c], vB[c]))
    assert len(ratios_0_16) == 1 and None not in ratios_0_16, f"Mismatch on const/x for ({ga},{gb}): {ratios_0_16}"
    r = next(iter(ratios_0_16))
    diffs = []
    for c in range(17, n_vars):
        d = Fraction(vA[c], 1) - r * Fraction(vB[c], 1)
        if d != 0:
            # Also record vA[c], r*vB[c]
            diffs.append((c - 17, float(d / (1 << s2)), float(Fraction(vA[c], 1 << s2)), float(r * Fraction(vB[c], 1 << s2))))
    pair_ratios.append((ga, gb, r))
    diff_stats.append((ga, gb, len(diffs), diffs))

print("ALL 112 unmatched L2 kind-2 pairs match EXACTLY on constant + all 16 x_i!")
diff_lens = [x[2] for x in diff_stats]
print(f"Number of differing g[1,*] coords per pair: min={min(diff_lens)}, max={max(diff_lens)}, mean={np.mean(diff_lens):.2f}")
# Check signs of diffs and signs of vA[c] and r*vB[c] on differing coords!
all_d_pos = all(d > 0 for _, _, _, ds in diff_stats for _, d, _, _ in ds)
all_d_neg = all(d < 0 for _, _, _, ds in diff_stats for _, d, _, _ in ds)
all_orig_neg = all(va < 0 and vb < 0 for _, _, _, ds in diff_stats for _, _, va, vb in ds)
orig_signs = [(va > 0, vb > 0, va == 0, vb == 0) for _, _, _, ds in diff_stats for _, _, va, vb in ds]
from collections import Counter
print(f"All diffs positive (A > r*B)? {all_d_pos}; All diffs negative? {all_d_neg}")
print(f"Signs of (vA, r*vB) on differing coords (va>0, vb>0, va==0, vb==0): {Counter(orig_signs)}")
print("Sample 10 unmatched L2 pairs (ga, gb, diffs=[(gid1, diff, vA, r*vB)]):")
for item in diff_stats[:10]:
    print(" ", item[0], item[1], [(g, round(d, 6), round(va, 6), round(vb, 6)) for g, d, va, vb in item[3]])

# Now check what happens at Layer 3 and Layer 4 if we map each unmatched gb -> ga (scaled by r)!
# i.e. test if W3, b3, W4, b4 are IDENTICAL modulo this L2 group pairing!
# Build mapping from (net, L2 unit) -> symbolic L2 expr using shared G2_0..192!
# Wait: also check L2 kind-0 and kind-1 units!
print("\nChecking L2 kind-0 and kind-1 units:")
for net in ["A", "B"]:
    k0 = [i for i in range(256) if kind2[net][i] == 0]
    k1 = [i for i in range(256) if kind2[net][i] == 1]
    print(f"  {net}: kind0={k0}, kind1={k1}")

# Build paired Layer 2 symbolic expressions (pretending the 112 paired L2 groups are the same symbol H2[ga]!)
# For ga in exact_pairs: canonA == canonB, so r = 1.
# For (ga, gb, r) in pair_ratios: vA = r * vB (except on those g[1,*] diffs!), so canon_A ≈ r * canon_B.
# Wait: for unit i in A in group ga with gscale gsA: pre_A = gsA * canonA / 2^s2.
# For unit j in B in group gb with gscale gsB: pre_B = gsB * canonB / 2^s2 ≈ (gsB / r) * canonA / 2^s2!
gb_to_ga_r = {gb: (ga, Fraction(1)) for ga, gb in exact_pairs}
for ga, gb, r in pair_ratios:
    gb_to_ga_r[gb] = (ga, r)

# Represent Layer 3 pre-activations in variables: 0..16 (1, x), 17..196 (g[1,*]), 197..197+192 (H2[0..192])
n_H2 = len(gA)
n_v3 = n_vars + n_H2
L3 = {"A": [None] * 256, "B": [None] * 256}
for net in ["A", "B"]:
    W3 = W[f"{net}_W3"]
    b3 = W[f"{net}_b3"]
    for i in range(256):
        vec = [Fraction(0)] * n_v3
        vec[0] = Fraction(float(b3[i]))
        for j in range(256):
            w = W3[i, j]
            if w == 0.0:
                continue
            wf = Fraction(float(w))
            k = kind2[net][j]
            if k == 0:
                continue
            elif k == 1:
                p = pre2[net][j]
                for c in range(n_vars):
                    if p[c]:
                        vec[c] += wf * Fraction(p[c], 1 << s2)
            else:
                if net == "A":
                    ga, gs = u2gA[j]
                    vec[n_vars + ga] += wf * gs
                else:
                    gb, gs = u2gB[j]
                    ga, r = gb_to_ga_r[gb]
                    vec[n_vars + ga] += wf * (Fraction(gs) / r)
        L3[net][i] = vec

# Check exact proportional matching of Layer 3 units under this L2 pairing!
def canon_frac(vec):
    for v in vec:
        if v != 0:
            s = abs(v)
            return tuple(x / s for x in vec), s
    return None, Fraction(0)

c3A = {}
for i in range(256):
    c, s = canon_frac(L3["A"][i])
    c3A.setdefault(c, []).append((i, s))
c3B = {}
for i in range(256):
    c, s = canon_frac(L3["B"][i])
    c3B.setdefault(c, []).append((i, s))

shared_c3 = set(c3A.keys()) & set(c3B.keys())
print(f"\nUnder paired L2 symbols H2[0..{n_H2-1}]:")
print(f"  L3 distinct rays: |A|={len(c3A)}, |B|={len(c3B)}, EXACTLY shared={len(shared_c3)}")
onlyA3 = [c for c in c3A if c not in c3B]
onlyB3 = [c for c in c3B if c not in c3A]
print(f"  L3 only_A rays: {len(onlyA3)} (units: {sum(len(c3A[c]) for c in onlyA3)}), only_B rays: {len(onlyB3)} (units: {sum(len(c3B[c]) for c in onlyB3)})")
