# WHY: Debug A4 and B92 matching in the certificate builder.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])

var_intervals = [(Fraction(-1,1), Fraction(1,1)) for _ in range(16)]
num_vars = 16

# Simulate processing A up to unit 4
pre_info_A = []
for i in range(5):  # units 0..4
    row = A_W1[i]; bias = A_b1[i]
    pre_const = bias
    pre_coeffs = {}
    for j, w in enumerate(row):
        if w != 0:
            pre_coeffs[j] = w
    # bounds
    L = pre_const
    U = pre_const
    for vidx, c in pre_coeffs.items():
        iv = var_intervals[vidx]
        if c > 0:
            L += c * iv[0]
            U += c * iv[1]
        else:
            L += c * iv[1]
            U += c * iv[0]
    if U <= 0:
        kind = 0; scale = Fraction(1,1); group = -1
    elif L >= 0:
        kind = 1; scale = Fraction(1,1); group = -1
    else:
        kind = 2
        vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
        pivot_idx = None; pivot_val = None
        for idx, val in enumerate(vec):
            if val != 0:
                pivot_idx = idx; pivot_val = val; break
        scale = abs(pivot_val)
        group = -1
    pre_info_A.append({'i': i, 'kind': kind, 'pre_const': pre_const, 'pre_coeffs': pre_coeffs, 'scale': scale, 'L': L, 'U': U})

# Now group for these first 5 units, simulating the grouping loop
group_map = {}
next_gid = 0
for info in pre_info_A:
    if info['kind'] != 2: continue
    pre_const = info['pre_const']; pre_coeffs = info['pre_coeffs']; scale = info['scale']
    vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
    e_tuple = tuple(v / scale for v in vec)
    print(f"A{info['i']}: scale={float(scale)}, e_tuple length={len(e_tuple)}, first elements={e_tuple[:5]}")
    if e_tuple not in group_map:
        gid = next_gid; next_gid += 1
        group_map[e_tuple] = gid
        # add g var (but we won't simulate add_g)
        # just increment num_vars
        # Actually, we need to know num_vars at each step.
        num_vars += 1  # This is what add_g does
    else:
        gid = group_map[e_tuple]
    info['group'] = gid

print("After A0..4, num_vars =", num_vars)
print("Groups:", group_map)

# Now process B92
i = 92
row = B_W1[i]; bias = B_b1[i]
pre_const = bias
pre_coeffs = {}
for j, w in enumerate(row):
    if w != 0:
        pre_coeffs[j] = w
L = pre_const; U = pre_const
for vidx, c in pre_coeffs.items():
    iv = var_intervals[vidx]
    if c > 0: L += c * iv[0]; U += c * iv[1]
    else: L += c * iv[1]; U += c * iv[0]
print(f"B92: L={float(L)}, U={float(U)}")
# It should be kind 2
vec = [pre_const] + [pre_coeffs.get(v, Fraction(0,1)) for v in range(num_vars)]
pivot_idx = None; pivot_val = None
for idx, val in enumerate(vec):
    if val != 0:
        pivot_idx = idx; pivot_val = val; break
scale = abs(pivot_val)
new_e = tuple(v / scale for v in vec)
print(f"B92: scale={float(scale)}, e_tuple length={len(new_e)}, first elements={new_e[:5]}")
# search
for e_existing, egid in group_map.items():
    match = True
    for idx in range(len(new_e)):
        v_existing = e_existing[idx] if idx < len(e_existing) else Fraction(0,1)
        if new_e[idx] != v_existing:
            match = False
            break
    if match:
        print("Match found with group", egid)
        break
else:
    print("No match found.")
    # print the first existing e tuple
    for e_existing, egid in group_map.items():
        print(f"Existing group {egid}: length {len(e_existing)}, first 5: {e_existing[:5]}")
        # compare element by element for first few
        for idx in range(min(len(new_e), len(e_existing))):
            if new_e[idx] != e_existing[idx]:
                print(f"  diff at idx {idx}: new={new_e[idx]}, existing={e_existing[idx]}")
                break
        break
