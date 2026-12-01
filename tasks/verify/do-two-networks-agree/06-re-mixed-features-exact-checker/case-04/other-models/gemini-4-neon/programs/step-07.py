# WHY: Solve exact LPs over [-1, 1]^16 for all 296 differing (L2_pair, L1_var) entries to test whether any Layer-2 unit in A and B actually differs on [-1, 1]^16, and find the exact max Layer-2 activation gap.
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

onlyA_l2, onlyB_l2 = [], []
for key, members in l2_gmap.items():
    d = dict(key)
    hA = [m for m in members if m[0]=="A"]
    hB = [m for m in members if m[0]=="B"]
    if hA and not hB: onlyA_l2.append((d, hA))
    elif hB and not hA: onlyB_l2.append((d, hB))

def to_vec(d):
    v = np.zeros(207)
    for k, val in d.items(): v[k] = float(val)
    return v
VA = np.array([to_vec(d) for d, _ in onlyA_l2])
VB = np.array([to_vec(d) for d, _ in onlyB_l2])
cos = (VA @ VB.T) / (np.linalg.norm(VA, axis=1, keepdims=True) @ np.linalg.norm(VB, axis=1, keepdims=True).T + 1e-30)
best_j = np.argmax(cos, axis=1)

# Base constraints for LP with variables [x_0..x_15, t_0..t_189, gamma] (total 207 vars)
# Rows 0..189: a_k^T x - t_k <= -d_k
A_base = np.zeros((192, 16 + 190 + 1), dtype=np.float64)
b_base = np.zeros(192, dtype=np.float64)
for k in range(190):
    ex = l1_vid_expr[17 + k]
    b_base[k] = -float(ex.get(0, 0))
    for j in range(16):
        A_base[k, j] = float(ex.get(j + 1, 0))
    A_base[k, 16 + k] = -1.0

bounds_lp = [(-1.0, 1.0)] * 16 + [(0.0, None)] * 190 + [(None, None)]
c_obj = np.zeros(16 + 190 + 1)
c_obj[-1] = -1.0 # maximize gamma

pos_results = []
all_gammas = []
for idx_a in range(len(onlyA_l2)):
    idx_b = best_j[idx_a]
    iA = onlyA_l2[idx_a][1][0][1]; iB = onlyB_l2[idx_b][1][0][1]
    eA = l2_pre["A"][iA]; eB = l2_pre["B"][iB]
    ratios = defaultdict(int)
    for v in set(eA) & set(eB): ratios[eA[v] / eB[v]] += 1
    r = max(ratios.items(), key=lambda kv: kv[1])[0]

    # Row 190: sum_k (-eA[17+k]) t_k + gamma <= eA[0]
    A_base[190, :] = 0.0
    for k in range(190):
        A_base[190, 16 + k] = -float(eA.get(17 + k, 0))
    A_base[190, -1] = 1.0
    b_base[190] = float(eA.get(0, 0))

    for v in sorted(set(eA) | set(eB)):
        dv = eA.get(v, Fraction(0)) - r * eB.get(v, Fraction(0))
        if dv == 0:
            continue
        # Row 191: gamma - dv * (a_v^T x + d_v) <= 0  <=>  -dv * a_v^T x + gamma <= dv * d_v
        ex_v = l1_vid_expr[v]
        A_base[191, :] = 0.0
        dv_f = float(dv)
        for j in range(16):
            A_base[191, j] = -dv_f * float(ex_v.get(j + 1, 0))
        A_base[191, -1] = 1.0
        b_base[191] = dv_f * float(ex_v.get(0, 0))

        res = linprog(c_obj, A_ub=A_base, b_ub=b_base, bounds=bounds_lp, method="highs")
        gamma = -res.fun
        all_gammas.append(gamma)
        if gamma > 1e-9:
            pos_results.append((gamma, idx_a, iA, iB, v, float(dv), res.x[:16].copy()))

all_gammas = np.array(all_gammas)
print(f"Solved {len(all_gammas)} LPs.")
print(f"gamma quantiles: {np.quantile(all_gammas, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1])}")
print(f"Count(gamma > 1e-9): {len(pos_results)}")
print(f"Count(gamma > 0): {np.sum(all_gammas > 0)}")
print(f"Top 15 largest gammas:")
pos_results.sort(key=lambda t: -t[0])
for g, idx_a, iA, iB, v, dv, xopt in pos_results[:15]:
    print(f"  gamma={g:.6g}, L2_pair={idx_a} (A:{iA}, B:{iB}), L1_var={v}, dv={dv:.6g}")
if pos_results:
    np.save("/work/top_xopts.npy", np.array([t[6] for t in pos_results[:16]]))
    print("Saved top candidate x vectors from LP witnesses to /work/top_xopts.npy")
