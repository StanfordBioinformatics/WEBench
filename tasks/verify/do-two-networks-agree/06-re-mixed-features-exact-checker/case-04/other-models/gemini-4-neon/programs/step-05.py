# WHY: Inspect the structure of the 102 differing Layer-2 pairs, the 97 involved Layer-1 variables, and whether Layer 3 and Layer 4 match once Layer-2 pairs are provisionally aligned (pure weight/expression comparison).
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
l1_vid_members = {}
l1_vid_expr = {}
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
    l1_vid_members[vid] = members
    l1_vid_expr[vid] = {v: c / s0 for v, c in l1_pre[N0][i0].items()}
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

# Print kind0 and kind1 bounds in L2
for N in ["A", "B"]:
    print(f"L2 Net {N} kind0 ({l2_k[N].count(0)}):", [(i, float(l2_b[N][i][0]), float(l2_b[N][i][1])) for i in range(256) if l2_k[N][i]==0])
    print(f"L2 Net {N} kind1 ({l2_k[N].count(1)}):", [(i, float(l2_b[N][i][0]), float(l2_b[N][i][1])) for i in range(256) if l2_k[N][i]==1][:8])

shared_l2, onlyA_l2, onlyB_l2 = [], [], []
for key, members in l2_gmap.items():
    d = dict(key)
    hA = [m for m in members if m[0]=="A"]
    hB = [m for m in members if m[0]=="B"]
    if hA and hB: shared_l2.append((d, hA, hB))
    elif hA: onlyA_l2.append((d, hA))
    else: onlyB_l2.append((d, hB))

def to_vec(d):
    v = np.zeros(207)
    for k, val in d.items(): v[k] = float(val)
    return v
VA = np.array([to_vec(d) for d, _ in onlyA_l2])
VB = np.array([to_vec(d) for d, _ in onlyB_l2])
cos = (VA @ VB.T) / (np.linalg.norm(VA, axis=1, keepdims=True) @ np.linalg.norm(VB, axis=1, keepdims=True).T + 1e-30)
best_j = np.argmax(cos, axis=1)

# Check if ALL 102 pairs have ALL negative weights on ALL L1 vars or mixed!
print("\nChecking structure of L2 shared vs unmatched units:")
for label, grp_list in [("shared_A", [mA for _, mA, _ in shared_l2]), ("onlyA", [mA for _, mA in onlyA_l2])]:
    neg_only = 0; pos_bias = 0; neg_bias = 0; has_x = 0
    los, his = [], []
    for mA in grp_list:
        iA = mA[0][1]
        e = l2_pre["A"][iA]
        l1_coeffs = [c for v, c in e.items() if v >= 17]
        if all(c < 0 for c in l1_coeffs): neg_only += 1
        if e.get(0, 0) > 0: pos_bias += 1
        else: neg_bias += 1
        if any(1 <= v <= 16 for v in e): has_x += 1
        los.append(float(l2_b["A"][iA][0]))
        his.append(float(l2_b["A"][iA][1]))
    print(f"  {label} (n={len(grp_list)}): all_L1_neg={neg_only}, pos_bias={pos_bias}, neg_bias={neg_bias}, has_x={has_x}")
    print(f"    lo quantiles: {np.quantile(los, [0, 0.25, 0.5, 0.75, 1])}")
    print(f"    hi quantiles: {np.quantile(his, [0, 0.25, 0.5, 0.75, 1])}")

# Check the 97 L1 vars that appear in diffs vs the other 93 L1 vars!
diff_vars = set()
diff_var_pairs = defaultdict(list)
for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    iA = onlyA_l2[idx_a][1][0][1]; iB = onlyB_l2[idx_b][1][0][1]
    eA = l2_pre["A"][iA]; eB = l2_pre["B"][iB]
    ratios = defaultdict(int)
    for v in set(eA) & set(eB): ratios[eA[v] / eB[v]] += 1
    r = max(ratios.items(), key=lambda kv: kv[1])[0]
    for v in set(eA) | set(eB):
        dv = eA.get(v, Fraction(0)) - r * eB.get(v, Fraction(0))
        if dv != 0:
            diff_vars.add(v)
            diff_var_pairs[v].append((iA, iB, dv, eA.get(v,0), r*eB.get(v,0)))

print(f"\nComparing the {len(diff_vars)} L1 vars in diffs vs {190 - len(diff_vars)} other L1 vars:")
for label, vset in [("in_diffs", sorted(diff_vars)), ("not_in_diffs", sorted(set(range(17, 207)) - diff_vars))]:
    u_vals = [float(var_bounds[v][1]) for v in vset]
    b0_vals = [float(l1_vid_expr[v].get(0, 0)) for v in vset]
    # Check ratio of hi / |lo| for each L1 var
    ratios_hl = []
    for v in vset:
        lo, hi = expr_bounds(l1_vid_expr[v], var_bounds)
        ratios_hl.append(float(hi / (-lo)))
    print(f"  {label} (n={len(vset)}): u_lk quantiles={np.quantile(u_vals, [0, 0.25, 0.5, 0.75, 1])}")
    print(f"    hi/(-lo) quantiles={np.quantile(ratios_hl, [0, 0.25, 0.5, 0.75, 1])}")
    print(f"    b0 quantiles={np.quantile(b0_vals, [0, 0.25, 0.5, 0.75, 1])}")

# NOW: Provisionally align the 102 L2 pairs (pretending eA == r * eB) and check L3 & L4!
prov_l2_post = {"A": [None]*256, "B": [None]*256}
for N in ["A", "B"]:
    for i in range(256):
        if l2_k[N][i] == 0: prov_l2_post[N][i] = {}
        elif l2_k[N][i] == 1: prov_l2_post[N][i] = l2_pre[N][i]

vid = 1000
for _, mA, mB in shared_l2:
    iA0 = mA[0][1]
    eA0 = l2_pre["A"][iA0]
    for N, i, _ in mA + mB:
        e = l2_pre[N][i]
        # exact ratio e / eA0
        v0 = next(iter(eA0))
        r = e[v0] / eA0[v0]
        prov_l2_post[N][i] = {vid: r}
    vid += 1

for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    mA = onlyA_l2[idx_a][1]; mB = onlyB_l2[idx_b][1]
    iA0 = mA[0][1]; eA0 = l2_pre["A"][iA0]
    for N, i, _ in mA:
        e = l2_pre[N][i]
        v0 = next(iter(eA0))
        r = e[v0] / eA0[v0]
        prov_l2_post[N][i] = {vid: r}
    for N, i, _ in mB:
        e = l2_pre[N][i]
        ratios = defaultdict(int)
        for v in set(e) & set(eA0): ratios[e[v] / eA0[v]] += 1
        r = max(ratios.items(), key=lambda kv: kv[1])[0]
        prov_l2_post[N][i] = {vid: r}
    vid += 1

# Check L3 under provisional alignment!
l3_pre = {"A": [], "B": []}
l3_gmap = defaultdict(list)
for N in ["A", "B"]:
    W3 = to_frac_mat(W[f"{N}_W3"]); b3 = to_frac_mat(W[f"{N}_b3"])
    for i in range(256):
        expr = defaultdict(Fraction)
        if b3[i] != 0: expr[0] += b3[i]
        for j, w in enumerate(W3[i]):
            if w == 0: continue
            for v, c in prov_l2_post[N][j].items():
                expr[v] += w * c
        expr = {v: c for v, c in expr.items() if c != 0}
        l3_pre[N].append(expr)
        key, s = canonicalize(expr)
        l3_gmap[key].append((N, i, s))

sh3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="A" for m in ms) and any(m[0]=="B" for m in ms))
oA3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="A" for m in ms) and not any(m[0]=="B" for m in ms))
oB3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="B" for m in ms) and not any(m[0]=="A" for m in ms))
print(f"\nPROVISIONAL L3 grouping (ignoring L2 diffs, including kind0/1): shared={sh3}, onlyA={oA3}, onlyB={oB3}")
