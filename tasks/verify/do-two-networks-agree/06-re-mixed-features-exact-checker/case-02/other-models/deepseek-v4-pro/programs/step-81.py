# WHY: Examine the pre-activation vector for A2[2] more carefully.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])

# Build layer 1 outputs using the correct grouping (shared)
var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

# We'll redo the layer 1 grouping exactly as before but with correct num_vars tracking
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
print("Layer 1 done, num_vars:", num_vars)

# Now compute pre-activation vector for A2[2]
i = 2
row = A_W2[i]; bias = A_b2[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w == 0: continue
    u_const, u_coeffs = A1_out[j]
    pre_const += w * u_const
    for vidx, c in u_coeffs.items():
        if vidx in pre_coeffs: pre_coeffs[vidx] += w * c
        else: pre_coeffs[vidx] = w * c

print("A2[2] pre_const:", pre_const, "=", float(pre_const))
print("Number of non-zero coeffs:", len(pre_coeffs))
# Print the first few coefficients (for x0..x3)
for v in range(16):
    if v in pre_coeffs:
        print(f"  x{v}: {float(pre_coeffs[v])}")
    else:
        print(f"  x{v}: 0")
# Print first few g coefficients
g_keys = sorted([v for v in pre_coeffs if v >= 16])
for v in g_keys[:5]:
    print(f"  g{v}: {float(pre_coeffs[v])}")
