# WHY: Find proportional matches between A2 and B2 units using exact pre-activation vectors.
import numpy as np
from fractions import Fraction
from collections import defaultdict

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])

# Build layer 1 shared groups (same as before, correct version)
var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

def process_layer1():
    group_map = {}
    group_gvar = {}
    next_gid = 0
    A_out = []
    B_out = []
    # store pre-activation info for later
    pre_info = []
    for net, W, b, out_list in [('A', A_W1, A_b1, A_out), ('B', B_W1, B_b1, B_out)]:
        for i in range(256):
            row = W[i]; bias = b[i]
            pre_const = bias
            pre_coeffs = {}
            for j, w in enumerate(row):
                if w != 0: pre_coeffs[j] = w
            L = pre_const; U = pre_const
            for vidx, c in pre_coeffs.items():
                iv = var_intervals[vidx]
                if c > 0: L += c * iv[0]; U += c * iv[1]
                else: L += c * iv[1]; U += c * iv[0]
            if U <= 0:
                kind = 0; out_list.append((Fraction(0,1), {}))
            elif L >= 0:
                kind = 1; out_list.append((pre_const, pre_coeffs.copy()))
            else:
                kind = 2
                vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
                pivot_idx = None; pivot_val = None
                for idx, val in enumerate(vec):
                    if val != 0: pivot_idx = idx; pivot_val = val; break
                scale = abs(pivot_val)
                e_tuple = tuple(v / scale for v in vec)
                if e_tuple not in group_map:
                    gid = next_gid; next_gid += 1
                    group_map[e_tuple] = gid
                    e_const = pre_const / scale
                    e_coeffs = {v: c / scale for v, c in pre_coeffs.items()}
                    gvar, u = num_vars, max(Fraction(0,1), U/scale)
                    # we don't have add_g function here, just simulate
                    # We'll just assign gvar = num_vars, increment, and set interval
                    var_intervals.append((Fraction(0,1), u))
                    num_vars += 1
                    group_gvar[gid] = gvar
                else:
                    gid = group_map[e_tuple]
                out_list.append((Fraction(0,1), {group_gvar[gid]: scale}))
    return A_out, B_out, group_gvar

A1_out, B1_out, gvar_L1 = process_layer1()
print("Layer 1 groups:", len(gvar_L1))
num_vars_L1 = len(var_intervals)  # should be 16 + groups

# Now compute pre-activation vectors for all A2 and B2 units
def get_pre_vec(W2, b2, prev_out):
    vecs = []
    for i in range(256):
        row = W2[i]; bias = b2[i]
        const = bias
        coeffs = {}
        for j, w in enumerate(row):
            if w == 0: continue
            u_const, u_coeffs = prev_out[j]
            const += w * u_const
            for vidx, c in u_coeffs.items():
                if vidx in coeffs: coeffs[vidx] += w * c
                else: coeffs[vidx] = w * c
        # build vector of length num_vars_L1+1: const then coeffs for vars 0..num_vars_L1-1
        vec = [const] + [coeffs.get(v, Fraction(0,1)) for v in range(num_vars_L1)]
        vecs.append(vec)
    return vecs

A2_vecs = get_pre_vec(A_W2, A_b2, A1_out)
B2_vecs = get_pre_vec(B_W2, B_b2, B1_out)

# Find proportional matches
# For each A2 unit, find a B2 unit with proportional vector (positive ratio)
matched_B = set()
pairs = []
for iA, vecA in enumerate(A2_vecs):
    # find first non-zero in vecA
    pivotA = None
    for val in vecA:
        if val != 0:
            pivotA = val
            break
    if pivotA is None:
        continue
    for iB, vecB in enumerate(B2_vecs):
        if iB in matched_B: continue
        # check proportionality
        ratio = None
        ok = True
        for a, b in zip(vecA, vecB):
            if a == 0 and b == 0: continue
            if a == 0 or b == 0: ok = False; break
            r = b / a
            if ratio is None: ratio = r
            elif ratio != r: ok = False; break
        if ok and ratio is not None and ratio > 0:
            pairs.append((iA, iB, ratio))
            matched_B.add(iB)
            break

print("Number of A2 units matched to B2:", len(pairs))
unmatched_A2 = [i for i in range(256) if i not in [p[0] for p in pairs]]
unmatched_B2 = [i for i in range(256) if i not in [p[1] for p in pairs]]
print("Unmatched A2:", len(unmatched_A2), "indices:", unmatched_A2[:20])
print("Unmatched B2:", len(unmatched_B2), "indices:", unmatched_B2[:20])
