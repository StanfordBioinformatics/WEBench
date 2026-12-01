# WHY: Check Layer-3/Layer-4 weight alignment under provisional Layer-2 matching, and solve exact LPs over [-1, 1]^16 to find the true maximum pre-activations of the 102 differing concave Layer-2 units.
import numpy as np
from fractions import Fraction
from collections import defaultdict
from scipy.optimize import linprog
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
l1_vid_expr = {} # vid -> dict(var -> Fraction) for e[1, k]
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

# --- Check provisional Layer 3 & Layer 4 ---
prov_l2_post = {"A": [None]*256, "B": [None]*256}
prov_l2_bounds = dict(var_bounds)
for N in ["A", "B"]:
    for i in range(256):
        if l2_k[N][i] == 0: prov_l2_post[N][i] = {}
        elif l2_k[N][i] == 1: prov_l2_post[N][i] = l2_pre[N][i]

vid = 1000
for _, mA, mB in shared_l2:
    iA0 = mA[0][1]; eA0 = l2_pre["A"][iA0]
    prov_l2_bounds[vid] = (Fraction(0), l2_b["A"][iA0][1])
    for N, i, _ in mA + mB:
        e = l2_pre[N][i]; v0 = next(iter(eA0))
        prov_l2_post[N][i] = {vid: e[v0] / eA0[v0]}
    vid += 1

for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    mA = onlyA_l2[idx_a][1]; mB = onlyB_l2[idx_b][1]
    iA0 = mA[0][1]; eA0 = l2_pre["A"][iA0]
    prov_l2_bounds[vid] = (Fraction(0), l2_b["A"][iA0][1])
    for N, i, _ in mA:
        e = l2_pre[N][i]; v0 = next(iter(eA0))
        prov_l2_post[N][i] = {vid: e[v0] / eA0[v0]}
    for N, i, _ in mB:
        e = l2_pre[N][i]
        ratios = defaultdict(int)
        for v in set(e) & set(eA0): ratios[e[v] / eA0[v]] += 1
        r = max(ratios.items(), key=lambda kv: kv[1])[0]
        prov_l2_post[N][i] = {vid: r}
    vid += 1

# Now Layer 3 with provisional L2
l3_pre = {"A": [], "B": []}
l3_k = {"A": [], "B": []}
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
        lo, hi = expr_bounds(expr, prov_l2_bounds)
        l3_pre[N].append(expr)
        if hi <= 0: l3_k[N].append(0)
        elif lo >= 0: l3_k[N].append(1)
        else:
            l3_k[N].append(2)
            key, s = canonicalize(expr)
            l3_gmap[key].append((N, i, s))

sh3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="A" for m in ms) and any(m[0]=="B" for m in ms))
oA3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="A" for m in ms) and not any(m[0]=="B" for m in ms))
oB3 = sum(1 for ms in l3_gmap.values() if any(m[0]=="B" for m in ms) and not any(m[0]=="A" for m in ms))
print(f"PROVISIONAL L3 kind2 only: shared={sh3}, onlyA={oA3}, onlyB={oB3}")
print(f"PROVISIONAL L3 kinds: A=(0:{l3_k['A'].count(0)}, 1:{l3_k['A'].count(1)}, 2:{l3_k['A'].count(2)}), B=(0:{l3_k['B'].count(0)}, 1:{l3_k['B'].count(1)}, 2:{l3_k['B'].count(2)})")

# Layer 4 with provisional L3
prov_l3_post = {"A": [None]*256, "B": [None]*256}
for N in ["A", "B"]:
    for i in range(256):
        if l3_k[N][i] == 0: prov_l3_post[N][i] = {}
        elif l3_k[N][i] == 1: prov_l3_post[N][i] = l3_pre[N][i]
vid3 = 2000
for key, members in l3_gmap.items():
    N0, i0, _ = members[0]; e0 = l3_pre[N0][i0]; v0 = next(iter(e0))
    for N, i, _ in members:
        prov_l3_post[N][i] = {vid3: l3_pre[N][i][v0] / e0[v0]}
    vid3 += 1

out_p = {}
for N in ["A", "B"]:
    W4 = to_frac_mat(W[f"{N}_W4"])[0]; b4 = to_frac_mat(W[f"{N}_b4"])[0]
    expr = defaultdict(Fraction)
    if b4 != 0: expr[0] += b4
    for j, w in enumerate(W4):
        if w == 0: continue
        for v, c in prov_l3_post[N][j].items():
            expr[v] += w * c
    out_p[N] = {v: c for v, c in expr.items() if c != 0}

pdiff = defaultdict(Fraction)
for v, c in out_p["A"].items(): pdiff[v] += c
for v, c in out_p["B"].items(): pdiff[v] -= c
pdiff = {v: c for v, c in pdiff.items() if c != 0}
print(f"PROVISIONAL L4 diff terms: {len(pdiff)}")
if pdiff:
    for v, c in sorted(pdiff.items())[:20]:
        print(f"  var {v}: {c} ({float(c)})")

# --- NOW SOLVE EXACT LP OVER [-1, 1]^16 FOR ALL 102 DIFFERING L2 UNITS ---
# Variables for LP: x_0..x_15 in [-1, 1], t_0..t_189 >= 0 (representing g_k for vid = 17..206)
# Constraint for each k in 0..189: a_k^T x - t_k <= -d_k
A_ub = np.zeros((190, 16 + 190), dtype=np.float64)
b_ub = np.zeros(190, dtype=np.float64)
for k in range(190):
    vid_k = 17 + k
    ex = l1_vid_expr[vid_k]
    b_ub[k] = -float(ex.get(0, 0))
    for j in range(16):
        A_ub[k, j] = float(ex.get(j + 1, 0))
    A_ub[k, 16 + k] = -1.0

bounds_lp = [(-1.0, 1.0)] * 16 + [(0.0, None)] * 190

max_A = []
max_B = []
x_opts = []
for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    iA = onlyA_l2[idx_a][1][0][1]; iB = onlyB_l2[idx_b][1][0][1]
    eA = l2_pre["A"][iA]; eB = l2_pre["B"][iB]
    ratios = defaultdict(int)
    for v in set(eA) & set(eB): ratios[eA[v] / eB[v]] += 1
    r = max(ratios.items(), key=lambda kv: kv[1])[0]

    # Maximize eA[0] + sum_{k} eA[17+k] * t_k  <=> minimize sum_{k} (-eA[17+k]) * t_k
    cA = np.zeros(16 + 190)
    for k in range(190):
        cA[16 + k] = -float(eA.get(17 + k, 0)) # positive since eA[17+k] < 0
    resA = linprog(cA, A_ub=A_ub, b_ub=b_ub, bounds=bounds_lp, method="highs")
    valA = float(eA.get(0, 0)) - resA.fun
    max_A.append(valA)
    x_opts.append(resA.x[:16])

    cB = np.zeros(16 + 190)
    for k in range(190):
        cB[16 + k] = -float(r * eB.get(17 + k, 0))
    resB = linprog(cB, A_ub=A_ub, b_ub=b_ub, bounds=bounds_lp, method="highs")
    valB = float(r * eB.get(0, 0)) - resB.fun
    max_B.append(valB)

max_A = np.array(max_A)
max_B = np.array(max_B)
print(f"\nEXACT LP global max over [-1, 1]^16 of the 102 differing L2 pairs:")
print(f"  max_A quantiles: {np.quantile(max_A, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])}")
print(f"  max_B quantiles: {np.quantile(max_B, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])}")
print(f"  count(max_A > 0) = {np.sum(max_A > 1e-9)}, count(max_A <= 0) = {np.sum(max_A <= 1e-9)}")
print(f"  count(max_B > 0) = {np.sum(max_B > 1e-9)}, count(max_B <= 0) = {np.sum(max_B <= 1e-9)}")
print(f"  max(max_A - max_B) = {np.max(max_A - max_B):.6g}, min(max_A - max_B) = {np.min(max_A - max_B):.6g}")
# Check if the optimal x points are similar across the 102 units
X_opts = np.array(x_opts)
print(f"  Std across the 102 optimal x vectors (per coord): {np.round(np.std(X_opts, axis=0), 4)}")
print(f"  First 3 optimal x vectors:\n{np.round(X_opts[:3], 4)}")
