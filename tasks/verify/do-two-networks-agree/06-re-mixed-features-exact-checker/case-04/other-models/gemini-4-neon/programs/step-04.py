# WHY: Inspect exact unnormalized differences between matched Layer-2 groups in A and B, and check how differences propagate to Layer 3 and Layer 4.
import numpy as np
from fractions import Fraction
from collections import defaultdict
import math

def to_frac_mat(arr):
    if arr.ndim == 1:
        return [Fraction(float(v)) for v in arr]
    return [[Fraction(float(v)) for v in row] for row in arr]

def expr_bounds(expr, var_bounds):
    lo = Fraction(0); hi = Fraction(0)
    for v, c in expr.items():
        if c == 0: continue
        if v == 0: lo += c; hi += c
        else:
            vlo, vhi = var_bounds[v]
            if c > 0: lo += c * vlo; hi += c * vhi
            else: lo += c * vhi; hi += c * vlo
    return lo, hi

def canonicalize(expr):
    items = sorted((v, c) for v, c in expr.items() if c != 0)
    if not items: return (), Fraction(0)
    v0, c0 = items[0]
    s = abs(c0)
    return tuple((v, c / s) for v, c in items), s

def choose_float_scales(scales):
    L = 1
    for s in scales: L = math.lcm(L, s.denominator)
    ints = [s.numerator * (L // s.denominator) for s in scales]
    G = 0
    for x in ints: G = math.gcd(G, x)
    ints = [x // G for x in ints]
    shift = max(ints).bit_length() - 1
    return [float(Fraction(x, 1 << shift)) for x in ints]

var_bounds = {i: (Fraction(-1), Fraction(1)) for i in range(1, 17)}
next_var_id = 17
prev_exprs = {
    "A": [{i + 1: Fraction(1)} for i in range(16)],
    "B": [{i + 1: Fraction(1)} for i in range(16)],
}

# --- Layer 1 ---
l1_pre = {"A": [], "B": []}
l1_b = {"A": [], "B": []}
l1_k = {"A": [], "B": []}
l1_gmap = defaultdict(list)
for N in ["A", "B"]:
    W1 = to_frac_mat(W[f"{N}_W1"]); b1 = to_frac_mat(W[f"{N}_b1"])
    for i in range(256):
        expr = {}
        if b1[i] != 0: expr[0] = b1[i]
        for j in range(16):
            if W1[i][j] != 0: expr[j+1] = W1[i][j]
        lo, hi = expr_bounds(expr, var_bounds)
        l1_pre[N].append(expr); l1_b[N].append((lo, hi))
        if hi <= 0: l1_k[N].append(0)
        elif lo >= 0: l1_k[N].append(1)
        else:
            l1_k[N].append(2)
            key, s = canonicalize(expr)
            l1_gmap[key].append((N, i, s))

l1_post = {"A": [None]*256, "B": [None]*256}
l1_vid_info = {}
for N in ["A", "B"]:
    for i in range(256):
        if l1_k[N][i] == 0: l1_post[N][i] = {}
        elif l1_k[N][i] == 1: l1_post[N][i] = l1_pre[N][i]

for key, members in l1_gmap.items():
    fscales = choose_float_scales([m[2] for m in members])
    N0, i0, _ = members[0]
    s0 = Fraction(fscales[0])
    u_lk = max(Fraction(0), l1_b[N0][i0][1] / s0)
    vid = next_var_id; next_var_id += 1
    var_bounds[vid] = (Fraction(0), u_lk)
    l1_vid_info[vid] = (dict(key), u_lk, members, fscales)
    for (N, i, _), flt_s in zip(members, fscales):
        l1_post[N][i] = {vid: Fraction(flt_s)}

# --- Layer 2 ---
l2_pre = {"A": [], "B": []}
l2_b = {"A": [], "B": []}
l2_k = {"A": [], "B": []}
l2_gmap = defaultdict(list)
for N in ["A", "B"]:
    W2 = to_frac_mat(W[f"{N}_W2"]); b2 = to_frac_mat(W[f"{N}_b2"])
    for i in range(256):
        expr = defaultdict(Fraction)
        if b2[i] != 0: expr[0] += b2[i]
        for j, w in enumerate(W2[i]):
            if w == 0: continue
            for v, c in l1_post[N][j].items():
                expr[v] += w * c
        expr = {v: c for v, c in expr.items() if c != 0}
        lo, hi = expr_bounds(expr, var_bounds)
        l2_pre[N].append(expr); l2_b[N].append((lo, hi))
        if hi <= 0: l2_k[N].append(0)
        elif lo >= 0: l2_k[N].append(1)
        else:
            l2_k[N].append(2)
            key, s = canonicalize(expr)
            l2_gmap[key].append((N, i, s))

# Check which vars appear in L2 expressions at all (especially vars 1..16!)
l2_has_x = {"A": 0, "B": 0}
for N in ["A", "B"]:
    for i in range(256):
        if any(1 <= v <= 16 for v in l2_pre[N][i]):
            l2_has_x[N] += 1
print("L2 units with nonzero x_1..x_16 coeff:", l2_has_x)

# Separate L2 groups
shared_l2, onlyA_l2, onlyB_l2 = [], [], []
for key, members in l2_gmap.items():
    d = dict(key)
    hA = [m for m in members if m[0]=="A"]
    hB = [m for m in members if m[0]=="B"]
    if hA and hB: shared_l2.append((d, hA, hB))
    elif hA: onlyA_l2.append((d, hA))
    else: onlyB_l2.append((d, hB))

# Match onlyA_l2 to onlyB_l2
def to_vec(d):
    v = np.zeros(207)
    for k, val in d.items(): v[k] = float(val)
    return v
VA = np.array([to_vec(d) for d, _ in onlyA_l2])
VB = np.array([to_vec(d) for d, _ in onlyB_l2])
cos = (VA @ VB.T) / (np.linalg.norm(VA, axis=1, keepdims=True) @ np.linalg.norm(VB, axis=1, keepdims=True).T + 1e-30)
best_j = np.argmax(cos, axis=1)

# Inspect exact unnormalized differences (scaled by representative A unit's scale!)
print("\nDetailed inspection of first 10 unmatched L2 pairs (using actual A and B unit pre-activation expressions):")
total_diff_entries = 0
all_diff_signs = defaultdict(int)
all_diff_exact_vals = defaultdict(int)
vars_in_diffs = set()
for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    _, mA = onlyA_l2[idx_a]
    _, mB = onlyB_l2[idx_b]
    iA = mA[0][1]; iB = mB[0][1]
    eA = l2_pre["A"][iA]; eB = l2_pre["B"][iB]
    # Find dominant ratio eA[v] / eB[v]
    ratios = defaultdict(int)
    for v in set(eA) & set(eB):
        ratios[eA[v] / eB[v]] += 1
    r = max(ratios.items(), key=lambda kv: kv[1])[0]
    diffs = {}
    for v in set(eA) | set(eB):
        dv = eA.get(v, Fraction(0)) - r * eB.get(v, Fraction(0))
        if dv != 0:
            diffs[v] = dv
            total_diff_entries += 1
            all_diff_signs[1 if dv > 0 else -1] += 1
            all_diff_exact_vals[dv] += 1
            vars_in_diffs.add(v)
    if idx_a < 10:
        print(f"  Pair {idx_a}: A_unit={iA} (n={len(mA)}), B_unit={iB} (n={len(mB)}), r=eA/eB={r}, eA[0]={eA.get(0,0)}, eB[0]={eB.get(0,0)}")
        print(f"    diffs (eA - r*eB): {sorted((v, str(c)) for v, c in diffs.items())}")
        # Also print actual eA[v] and r*eB[v] for those diff vars!
        for v in sorted(diffs):
            print(f"      var {v}: eA={eA.get(v,0)}, r*eB={r*eB.get(v,0)}, diff={diffs[v]}")

print(f"\nTotal diff entries across all 102 pairs: {total_diff_entries}")
print("Diff signs (eA - r*eB):", dict(all_diff_signs))
print("Number of distinct vars involved in diffs:", len(vars_in_diffs), "min_v=", min(vars_in_diffs), "max_v=", max(vars_in_diffs))
print("Top 15 exact diff values (in eA - r*eB):", sorted(all_diff_exact_vals.items(), key=lambda kv: -kv[1])[:15])
