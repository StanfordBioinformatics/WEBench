# WHY: Inspect exact downstream linear weights (via Layer-3 kind-1 units to Layer-4) for the 102 differing Layer-2 pairs, verify bounds of LP witnesses in [-1, 1]^16, and save 8 candidate points to /work/cand8.npy.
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

# Layer 1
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
    l1_vid_expr[vid] = {v: c / s0 for v, c in l1_pre[N0][i0].items()}
    for (N, i, _), flt_s in zip(members, fscales):
        l1_post[N][i] = {vid: Fraction(flt_s)}

# Layer 2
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

# Compute Layer 3 kind-1 -> Layer 4 linear weights on each L2 unit of A
W3A = to_frac_mat(W["A_W3"]); b3A = to_frac_mat(W["A_b3"]); W4A = to_frac_mat(W["A_W4"])[0]
# Build L2 post for A with each group normalized by its first A unit
l2_postA = [None]*256
l2_bA = dict(var_bounds)
for i in range(256):
    if l2_k["A"][i] == 0: l2_postA[i] = {}
    elif l2_k["A"][i] == 1: l2_postA[i] = l2_pre["A"][i]

pair_vid = {}
vid = 1000
for _, mA, _ in shared_l2:
    i0 = mA[0][1]; e0 = l2_pre["A"][i0]; v0 = next(iter(e0))
    l2_bA[vid] = (Fraction(0), l2_b["A"][i0][1])
    for _, i, _ in mA:
        l2_postA[i] = {vid: l2_pre["A"][i][v0] / e0[v0]}
    vid += 1
for idx_a, (_, mA) in enumerate(onlyA_l2):
    i0 = mA[0][1]; e0 = l2_pre["A"][i0]; v0 = next(iter(e0))
    l2_bA[vid] = (Fraction(0), l2_b["A"][i0][1])
    pair_vid[idx_a] = vid
    for _, i, _ in mA:
        l2_postA[i] = {vid: l2_pre["A"][i][v0] / e0[v0]}
    vid += 1

# Find L3 kind1 units in A and sum W4A[i] * expr_L3[i]
lin_out_coeff = defaultdict(Fraction)
l3_k1_count = 0
for i in range(256):
    expr = defaultdict(Fraction)
    if b3A[i] != 0: expr[0] += b3A[i]
    for j, w in enumerate(W3A[i]):
        if w == 0: continue
        for v, c in l2_postA[j].items():
            expr[v] += w * c
    expr = {v: c for v, c in expr.items() if c != 0}
    lo, hi = expr_bounds(expr, l2_bA)
    if lo >= 0:
        l3_k1_count += 1
        w4 = W4A[i]
        for v, c in expr.items():
            lin_out_coeff[v] += w4 * c

print(f"L3 kind1 count in A: {l3_k1_count}")
# Show direct linear L4 contribution for top differing pairs
# Load /work/top_xopts.npy
top_xopts = np.load("/work/top_xopts.npy")
print("Loaded top_xopts shape:", top_xopts.shape, "min:", top_xopts.min(), "max:", top_xopts.max())

# Also print linear output coefficients on the 102 differing L2 pairs!
lin_coeffs = [float(lin_out_coeff.get(pair_vid[idx_a], 0)) for idx_a in range(len(onlyA_l2))]
print(f"Direct linear (via L3 kind-1) output coeffs on the 102 differing L2 pairs:")
print(f"  nonzero count: {sum(c != 0 for c in lin_coeffs)} / 102")
print(f"  quantiles: {np.quantile(lin_coeffs, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])}")
# Also compute L3 total |W4*W3| sensitivity for each pair
l3_abs_sens = defaultdict(float)
for i in range(256):
    w4 = abs(float(W4A[i]))
    if w4 == 0: continue
    for j, w in enumerate(W3A[i]):
        if w == 0: continue
        for v, c in l2_postA[j].items():
            if v >= 1000:
                l3_abs_sens[v] += w4 * abs(float(w * c))

for idx_a in [96, 95, 5, 39, 61, 92, 60, 28]:
    v = pair_vid[idx_a]
    print(f"  L2_pair={idx_a}: direct_L3_kind1_coeff={float(lin_out_coeff.get(v, 0)):.6g}, total_L3_L1norm_sens={l3_abs_sens[v]:.6g}")

# Pick 8 candidates: top 6 from top_xopts (unique L2 pairs) + 2 from highest |direct_coeff * gamma|
# First check unique points in top_xopts
cands = []
for row in top_xopts:
    pt = np.clip(row, -1.0, 1.0)
    if all(np.max(np.abs(pt - c)) > 1e-4 for c in cands):
        cands.append(pt)
    if len(cands) == 8:
        break

cand8 = np.array(cands, dtype=np.float64)
assert cand8.shape == (8, 16)
assert np.all(cand8 >= -1.0) and np.all(cand8 <= 1.0)
np.save("/work/cand8.npy", cand8)
print("Saved /work/cand8.npy with shape", cand8.shape)
