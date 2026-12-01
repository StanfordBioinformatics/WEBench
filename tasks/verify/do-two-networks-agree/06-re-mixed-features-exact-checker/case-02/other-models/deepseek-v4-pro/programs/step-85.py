# WHY: Compare e tuples of A2[2] and B2[3] exactly.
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

# Rebuild layer 1 correctly
var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

def process_layer1():
    group_map = {}
    group_gvar = {}
    next_gid = 0
    A_out = []
    B_out = []
    global num_vars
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
                out_list.append((Fraction(0,1), {}))
            elif L >= 0:
                out_list.append((pre_const, pre_coeffs.copy()))
            else:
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
                    U_e = e_const
                    for v, c in e_coeffs.items():
                        iv = var_intervals[v]
                        if c > 0: U_e += c * iv[1]
                        else: U_e += c * iv[0]
                    u = max(Fraction(0,1), U_e)
                    gvar = num_vars
                    num_vars += 1
                    var_intervals.append((Fraction(0,1), u))
                    group_gvar[gid] = gvar
                else:
                    gid = group_map[e_tuple]
                out_list.append((Fraction(0,1), {group_gvar[gid]: scale}))
    return A_out, B_out

A1_out, B1_out = process_layer1()
num_vars_L1 = num_vars
print("num_vars after layer 1:", num_vars_L1)

def get_pre_vec(W2, b2, prev_out, idx):
    row = W2[idx]; bias = b2[idx]
    const = bias
    coeffs = {}
    for j, w in enumerate(row):
        if w == 0: continue
        u_const, u_coeffs = prev_out[j]
        const += w * u_const
        for vidx, c in u_coeffs.items():
            if vidx in coeffs: coeffs[vidx] += w * c
            else: coeffs[vidx] = w * c
    vec = [const] + [coeffs.get(v, Fraction(0,1)) for v in range(num_vars_L1)]
    return vec

vecA = get_pre_vec(A_W2, A_b2, A1_out, 2)
vecB = get_pre_vec(B_W2, B_b2, B1_out, 3)

# Find scales
pivotA = None; pivotA_val = None
for idx, val in enumerate(vecA):
    if val != 0: pivotA = idx; pivotA_val = val; break
scaleA = abs(pivotA_val)
pivotB = None; pivotB_val = None
for idx, val in enumerate(vecB):
    if val != 0: pivotB = idx; pivotB_val = val; break
scaleB = abs(pivotB_val)

print(f"A2[2] pivot idx={pivotA}, val={float(pivotA_val)}, scale={float(scaleA)}")
print(f"B2[3] pivot idx={pivotB}, val={float(pivotB_val)}, scale={float(scaleB)}")

# Normalize
eA = tuple(v / scaleA for v in vecA)
eB = tuple(v / scaleB for v in vecB)
print("Lengths:", len(eA), len(eB))
print("Equal?", eA == eB)
# Find first difference
for idx in range(len(eA)):
    if eA[idx] != eB[idx]:
        print(f"First diff at idx {idx}: A={float(eA[idx])}, B={float(eB[idx])}")
        break
