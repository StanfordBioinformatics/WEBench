# WHY: Check the ratios c for layer 1 groups to see if they are dyadic (representable as float64 exactly).
import numpy as np
from fractions import Fraction as Frac
import math

# Load arrays
arrays = {k: W[k] for k in W.keys()}
max_denom = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom: max_denom = d
M = max_denom

def to_int(val):
    if val == 0: return 0
    n, d = float(val).as_integer_ratio()
    return n * (M // d)

def mat_to_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_to_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1_i = mat_to_int(arrays['A_W1']); A_b1_i = vec_to_int(arrays['A_b1'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])

units1 = []
for src, W_i, b_i in [('A', A_W1_i, A_b1_i), ('B', B_W1_i, B_b1_i)]:
    for i in range(256):
        units1.append({'src': src, 'idx': i, 'w': W_i[i], 'b': b_i[i]})

for u in units1:
    w = u['w']; b = u['b']
    sum_abs = sum(abs(wj) for wj in w)
    L_int = b - sum_abs; U_int = b + sum_abs
    u['L_int'] = L_int; u['U_int'] = U_int
    if U_int <= 0: u['kind'] = 0
    elif L_int >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_1 = [u for u in units1 if u['kind'] == 2]
print(f"Layer 1 kind2: {len(kind2_1)}")

def is_pos_mult_int(v, w):
    for i in range(17):
        if v[i] != 0:
            if (v[i] > 0 and w[i] <= 0) or (v[i] < 0 and w[i] >= 0): return False, None, None
            num = w[i]; den = v[i]
            if den < 0: num = -num; den = -den
            for j in range(17):
                if w[j] * v[i] != w[i] * v[j]: return False, None, None
            return True, num, den
    return False, None, None

groups1 = []; group_repr_v1 = []
for u in kind2_1:
    v = u['w'] + [u['b']]
    placed = False
    for g_idx, rep_v in enumerate(group_repr_v1):
        ok, num, den = is_pos_mult_int(rep_v, v)
        if ok:
            groups1[g_idx].append(u)
            u['c_num'] = num; u['c_den'] = den
            placed = True; break
    if not placed:
        groups1.append([u]); group_repr_v1.append(v)
        u['c_num'] = 1; u['c_den'] = 1

# Examine some c values
print("Sample c values (as Fractions) for layer 1 groups:")
for g_idx in range(min(5, len(groups1))):
    g_units = groups1[g_idx]
    for u in g_units[:3]:
        c = Frac(u['c_num'], u['c_den'])
        print(f"  Unit {u['src']}{u['idx']}: c = {c} = {float(c)}")
        # Check if c is exactly representable as float64
        f = float(c)
        if Frac(f).as_integer_ratio() != (c.numerator, c.denominator):
            print(f"    NOT exactly representable! float={f}, exact={c}")
        else:
            print(f"    exactly representable as float64")

# Actually, float(c) converts Fraction to the nearest float64. We can check exactness by comparing Fraction(f) with c.
# Let's do that.
