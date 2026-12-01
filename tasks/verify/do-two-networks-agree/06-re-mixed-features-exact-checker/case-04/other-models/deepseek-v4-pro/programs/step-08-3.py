# WHY: Continue to examine c values and decide on scale strategy. Also complete the certificate building with proper scale selection.
import numpy as np
from fractions import Fraction as Frac
import math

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

K1 = len(groups1)
print(f"Number of groups L1: {K1}")

# Check representability of c values
print("Checking c representability for layer 1 groups...")
non_representable = 0
for g_idx, g_units in enumerate(groups1):
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        f = float(c)
        if Frac(f) != c:
            non_representable += 1
print(f"Non-representable c count: {non_representable} out of {len(kind2_1)}")

# If non_representable > 0, we need to adjust s_rep.
# Strategy: For each group, we can choose a base scale s_rep such that all s_i = s_rep * c_i are exactly representable.
# Since c_i = num_i / den_i, we want to find a dyadic s_rep such that s_rep * num_i / den_i is dyadic for all i.
# We can set s_rep = D * 2^k, where D = lcm of the denominators' odd parts? Actually, to make s_i dyadic, we need s_rep * c_i to have denominator a power of 2.
# Write c_i = (odd_i / 2^{p_i}) * (some power of 2)? Actually, since weights are dyadic, c_i is a rational number. Its denominator can be factored as 2^a * odd. To make s_i dyadic, s_rep must provide the odd factors. So we can set s_rep = (product of all distinct odd factors) * 2^some_exponent. That will make each s_i an integer times a power of 2. The integer might be large but representable if within 53 bits.
# Let's compute for each group the required s_rep to make all scales exactly representable and within [1e-12, 1e12].
# We'll do this later. For now, let's see if non-representable is zero.

# Actually, we can use Fraction.limit_denominator? No, we need exact.
# Let's just print the first few non-representable ones.
for g_idx, g_units in enumerate(groups1):
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        f = float(c)
        if Frac(f) != c:
            print(f"Non-rep: {u['src']}{u['idx']} c={c} float={f} exact_float={Frac(f)}")
            break
    else:
        continue
    break
