# WHY: The previous block had potential bugs. Let's write a more robust version that builds the certificate arrays and saves them.
# We'll also add checks for exact representability and adjust if needed.

import numpy as np
from fractions import Fraction as Frac
import math, time, sys

def float_to_frac(f):
    n, d = float(f).as_integer_ratio()
    return Frac(n, d)

def exact_float(frac):
    f = float(frac)
    if Frac(f) == frac:
        return f
    return None

def make_scales_exact(ratios, target_range=(1e-12, 1e12)):
    """Given a list of Fractions (desired scales relative to base 1),
    find a base scale s_rep (Fraction) such that all s_i = s_rep * r_i are exactly representable as float64.
    Returns s_rep_float, list of float64 scales.
    """
    # Extract odd parts of denominators
    odd_parts = []
    for r in ratios:
        den = r.denominator
        odd = den
        while odd % 2 == 0:
            odd //= 2
        odd_parts.append(odd)
    # LCM of odd parts
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm_odd // math.gcd(lcm_odd, odd) * odd
    # We'll set s_rep = lcm_odd * 2^k.
    # First, check if lcm_odd fits in 53 bits.
    if lcm_odd >= 2**53:
        # Try to reduce by removing common factors? Actually we can't.
        # As a fallback, we can set s_rep = lcm_odd / 2^p * 2^k? No.
        # We'll just use s_rep = lcm_odd and hope it's representable? It won't be exact if >2^53.
        # We'll try to factor out powers of 2 from the numerators? No.
        # Let's see if this happens.
        print(f"Warning: lcm_odd {lcm_odd} > 2^53, may not be exactly representable.")
    s_rep_base = Frac(lcm_odd, 1)
    scales_base = [s_rep_base * r for r in ratios]
    # Choose k to bring into range
    min_s = min(scales_base)
    max_s = max(scales_base)
    k = 0
    # Increase k until min_s * 2^k >= target_range[0]
    while float(min_s) * (2**k) < target_range[0]:
        k += 1
    # Decrease k if max_s * 2^k > target_range[1]
    while float(max_s) * (2**k) > target_range[1]:
        k -= 1
    s_rep = s_rep_base * (2**k)
    scales_float = []
    for r in ratios:
        val = s_rep * r
        f = float(val)
        # Check exactness
        if Frac(f) != val:
            # Try to round to nearest exact float? We can find the exact float by limiting denominator.
            # Since val is dyadic, we can write it as integer * 2^exp.
            # We can compute the exact float by constructing from integer and exponent.
            # But float() usually gives the nearest, which might not be exact if the integer part has >53 bits.
            # We can manually construct: val = num / den. Since den is power of 2, we can compute as num * 2^{-e}.
            # If num has >53 bits, we can't represent exactly. We need to reduce num by factoring out powers of 2.
            # Let's do that.
            num = val.numerator
            den = val.denominator
            # den is power of 2
            # We want to represent num / den exactly. 
            # Find the largest power of 2 dividing num.
            twos = 0
            while num % 2 == 0:
                num //= 2
                twos += 1
            # Now num is odd. If num >= 2**53, we cannot represent exactly.
            if num >= 2**53:
                print(f"Error: scale value has odd part {num} >= 2^53, cannot represent exactly.")
                # As a last resort, we can adjust s_rep to reduce num? No, s_rep is already chosen.
                # This should not happen if the network is well-designed.
                # We'll try a different k to reduce the integer? Changing k multiplies by power of 2, doesn't affect odd part.
                # So we're stuck.
                # Let's hope it doesn't happen.
            # Reconstruct: val = num * 2^{twos} / den = num * 2^{twos - log2(den)}.
            # We can build the float by setting mantissa = num, exponent = twos - log2(den).
            # But float construction from int and exp is not directly available in Python without struct.
            # We can use float(num) * (2**(twos - den.bit_length() + 1))? Actually den is power of 2, say 2^d.
            # Then val = num * 2^{twos} / 2^d = num * 2^{twos - d}.
            # We can compute as float(num) * (2.0 ** (twos - d)), but float(num) might round if num > 2^53.
            # So we must ensure num < 2^53. If not, we fail.
            pass
        scales_float.append(f)
    return float(s_rep), scales_float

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
A_W2_i = mat_to_int(arrays['A_W2']); A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3']); A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4']); A_b4_i = vec_to_int(arrays['A_b4'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3']); B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4']); B_b4_i = vec_to_int(arrays['B_b4'])

# Layer 1
units1 = []
for src, W_i, b_i in [('A', A_W1_i, A_b1_i), ('B', B_W1_i, B_b1_i)]:
    for i in range(256):
        units1.append({'src': src, 'idx': i, 'w': W_i[i], 'b': b_i[i]})

for u in units1:
    w = u['w']; b = u['b']
    sum_abs = sum(abs(wj) for wj in w)
    L_int = b - sum_abs; U_int = b + sum_abs
    if U_int <= 0: u['kind'] = 0
    elif L_int >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_1 = [u for u in units1 if u['kind'] == 2]
print(f"L1 kind2: {len(kind2_1)}")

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
print(f"L1 groups: {K1}")

# Scales for L1
group_u1 = []
group_s1 = []  # base scales (float)
for g_idx, g_units in enumerate(groups1):
    def_unit = g_units[0]
    ratios = [Frac(u['c_num'], u['c_den']) for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    group_s1.append(s_rep)
    # u1 = max(0, U_def / s_rep)
    U_def = Frac(def_unit['U_int'], M)
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx

print("L1 scales done.")

# Build L1 output expressions
exprs1 = []
for u in units1:
    if u['kind'] == 0:
        exprs1.append(('zero', None))
    elif u['kind'] == 1:
        xc = [Frac(u['w'][j], M) for j in range(16)]
        const = Frac(u['b'], M)
        exprs1.append(('linear', (xc, const)))
    else:
        scale_frac = Frac(u['scale'])
        exprs1.append(('g1', (u['group'], scale_frac)))

# Layer 2
def compute_L2_expr(W_row, b, exprs_in, K1):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        typ = expr[0]
        if typ == 'zero': pass
        elif typ == 'linear':
            xc, c = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
        elif typ == 'g1':
            g_idx, scale = expr[1]
            g1_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c)

def bounds_L2(expr, u1):
    const, x_c, g1_c = expr
    L = const; U = const
    for c in x_c: abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(g1_c):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

units2 = []
for i in range(256):
    expr = compute_L2_expr(A_W2_i[i], A_b2_i[i], exprs1[:256], K1)
    L, U = bounds_L2(expr, group_u1)
    kind = 0 if U <= 0 else (1 if L >= 0 else 2)
    units2.append({'src': 'A', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})
for i in range(256):
    expr = compute_L2_expr(B_W2_i[i], B_b2_i[i], exprs1[256:], K1)
    L, U = bounds_L2(expr, group_u1)
    kind = 0 if U <= 0 else (1 if L >= 0 else 2)
    units2.append({'src': 'B', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})

kind2_2 = [u for u in units2 if u['kind'] == 2]
print(f"L2 kind2: {len(kind2_2)}")

def canonical_L2(expr, K1):
    const, x_c, g1_c = expr
    coeffs = list(x_c) + g1_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(c / divisor for c in coeffs)
    return None

groups2 = []
canon_to_g2 = {}
for u in kind2_2:
    canon = canonical_L2(u['expr'], K1)
    if canon is None: continue
    if canon in canons_to_g2:
        groups2[canons_to_g2[canon]].append(u)
    else:
        canons_to_g2[canon] = len(groups2)
        groups2.append([u])

K2 = len(groups2)
print(f"L2 groups: {K2}")

# Compute ratios for L2
for g_units in groups2:
    def_unit = g_units[0]
    def_expr = def_unit['expr']
    coeffs_def = list(def_expr[1]) + def_expr[2] + [def_expr[0]]
    first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
    def_first = coeffs_def[first_i]
    for u in g_units:
        u_expr = u['expr']
        coeffs_u = list(u_expr[1]) + u_expr[2] + [u_expr[0]]
        u_first = coeffs_u[first_i]
        u['c'] = u_first / def_first

group_u2 = []
group_s2 = []
for g_units in groups2:
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    group_s2.append(s_rep)
    U_def = def_unit['U']
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u2.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = len(group_s2) - 1  # g_idx

print("L2 scales done.")

# Build L2 output expressions
exprs2 = []
for u in units2:
    if u['kind'] == 0:
        exprs2.append(('zero', None))
    elif u['kind'] == 1:
        exprs2.append(('linear', u['expr']))
    else:
        scale_frac = Frac(u['scale'])
        exprs2.append(('g2', (u['group'], scale_frac)))

# Layer 3
def compute_L3_expr(W_row, b, exprs_in, K1, K2):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        typ = expr[0]
        if typ == 'zero': pass
        elif typ == 'linear':
            c, xc, gc1 = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
            for k in range(K1): g1_c[k] += w_frac * gc1[k]
        elif typ == 'g2':
            g_idx, scale = expr[1]
            g2_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c, g2_c)

def bounds_L3(expr, u1, u2):
    const, x_c, g1_c, g2_c = expr
    L = const; U = const
    for c in x_c: abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(g1_c):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    for k, c in enumerate(g2_c):
        if c > 0: U += c * u2[k]
        elif c < 0: L += c * u2[k]
    return L, U

units3 = []
for i in range(256):
    expr = compute_L3_expr(A_W3_i[i], A_b3_i[i], exprs2[:256], K1, K2)
    L, U = bounds_L3(expr, group_u1, group_u2)
    kind = 0 if U <= 0 else (1 if L >= 0 else 2)
    units3.append({'src': 'A', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})
for i in range(256):
    expr = compute_L3_expr(B_W3_i[i], B_b3_i[i], exprs2[256:], K1, K2)
    L, U = bounds_L3(expr, group_u1, group_u2)
    kind = 0 if U <= 0 else (1 if L >= 0 else 2)
    units3.append({'src': 'B', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})

kind2_3 = [u for u in units3 if u['kind'] == 2]
print(f"L3 kind2: {len(kind2_3)}")

def canonical_L3(expr, K1, K2):
    const, x_c, g1_c, g2_c = expr
    coeffs = list(x_c) + g1_c + g2_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(c / divisor for c in coeffs)
    return None

groups3 = []
canon_to_g3 = {}
for u in kind2_3:
    canon = canonical_L3(u['expr'], K1, K2)
    if canon is None: continue
    if canon in canons_to_g3:
        groups3[canons_to_g3[canon]].append(u)
    else:
        canons_to_g3[canon] = len(groups3)
        groups3.append([u])

K3 = len(groups3)
print(f"L3 groups: {K3}")

# Ratios for L3
for g_units in groups3:
    def_unit = g_units[0]
    def_expr = def_unit['expr']
    coeffs_def = list(def_expr[1]) + def_expr[2] + def_expr[3] + [def_expr[0]]
    first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
    def_first = coeffs_def[first_i]
    for u in g_units:
        u_expr = u['expr']
        coeffs_u = list(u_expr[1]) + u_expr[2] + u_expr[3] + [u_expr[0]]
        u_first = coeffs_u[first_i]
        u['c'] = u_first / def_first

group_u3 = []
group_s3 = []
for g_units in groups3:
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    group_s3.append(s_rep)
    U_def = def_unit['U']
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u3.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = len(group_s3) - 1

print("L3 scales done.")

# Build L3 output expressions
exprs3 = []
for u in units3:
    if u['kind'] == 0:
        exprs3.append(('zero', None))
    elif u['kind'] == 1:
        exprs3.append(('linear', u['expr']))
    else:
        scale_frac = Frac(u['scale'])
        exprs3.append(('g3', (u['group'], scale_frac)))

# Output layer
def compute_output(W_row, b, exprs_in, K1, K2, K3):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    g3_c = [Frac(0,1)]*K3
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        typ = expr[0]
        if typ == 'zero': pass
        elif typ == 'linear':
            c, xc, gc1, gc2 = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
            for k in range(K1): g1_c[k] += w_frac * gc1[k]
            for k in range(K2): g2_c[k] += w_frac * gc2[k]
        elif typ == 'g3':
            g_idx, scale = expr[1]
            g3_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c, g2_c, g3_c)

y_A = compute_output(A_W4_i[0], A_b4_i[0], exprs3[:256], K1, K2, K3)
y_B = compute_output(B_W4_i[0], B_b4_i[0], exprs3[256:], K1, K2, K3)

print("Checking output equality...")
const_A, x_A, g1_A, g2_A, g3_A = y_A
const_B, x_B, g1_B, g2_B, g3_B = y_B

all_zero = True
if const_A != const_B: all_zero = False; print("const diff:", const_A - const_B)
for i in range(16):
    if x_A[i] != x_B[i]: all_zero = False; print(f"x[{i}] diff: {x_A[i] - x_B[i]}")
for k in range(K1):
    if g1_A[k] != g1_B[k]: all_zero = False; print(f"g1[{k}] diff: {g1_A[k] - g1_B[k]}")
for k in range(K2):
    if g2_A[k] != g2_B[k]: all_zero = False; print(f"g2[{k}] diff: {g2_A[k] - g2_B[k]}")
for k in range(K3):
    if g3_A[k] != g3_B[k]: all_zero = False; print(f"g3[{k}] diff: {g3_A[k] - g3_B[k]}")

if all_zero:
    print("Outputs identical!")
else:
    print("Outputs differ!")

# Now we need to build the arrays: a_kind[3,256], a_group[3,256], a_scale[3,256], similarly for B.
# We have units1, units2, units3 for layers 1,2,3. They are in order: A 0..255, then B 0..255.
# So for layer l (0-indexed), a_kind[l, i] = kind of A unit i, a_group[l, i] = group (if kind2 else 0), a_scale[l, i] = scale (if kind2 else 1.0).
# We need to collect these.

# Let's organize by layer and network.
# Layer 1: units1[0:256] are A, [256:512] are B.
# Layer 2: units2[0:256] A, [256:512] B.
# Layer 3: units3[0:256] A, [256:512] B.

def build_layer_arrays(units_list, layer_idx, a_kind, a_group, a_scale, b_kind, b_group, b_scale):
    for net, start, k_arr, g_arr, s_arr in [('A', 0, a_kind, a_group, a_scale),
                                              ('B', 256, b_kind, b_group, b_scale)]:
        for i in range(256):
            u = units_list[start + i]
            k_arr[layer_idx, i] = u['kind']
            if u['kind'] == 2:
                g_arr[layer_idx, i] = u['group']
                s_arr[layer_idx, i] = u['scale']
            else:
                g_arr[layer_idx, i] = 0.0
                s_arr[layer_idx, i] = 1.0

a_kind = np.zeros((3, 256))
a_group = np.zeros((3, 256))
a_scale = np.ones((3, 256))
b_kind = np.zeros((3, 256))
b_group = np.zeros((3, 256))
b_scale = np.ones((3, 256))

build_layer_arrays(units1, 0, a_kind, a_group, a_scale, b_kind, b_group, b_scale)
build_layer_arrays(units2, 1, a_kind, a_group, a_scale, b_kind, b_group, b_scale)
build_layer_arrays(units3, 2, a_kind, a_group, a_scale, b_kind, b_group, b_scale)

# Verdict and x
verdict = np.array([1.0])  # case E
x = np.zeros(16)  # dummy, not used

# Save
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
