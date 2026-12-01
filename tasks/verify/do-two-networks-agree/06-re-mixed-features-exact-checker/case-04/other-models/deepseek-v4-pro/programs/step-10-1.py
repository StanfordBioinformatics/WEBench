# WHY: Build the certificate with proper scale selection ensuring exact float64 representability.
# We'll compute the whole pipeline and save the answer arrays.

import numpy as np
from fractions import Fraction as Frac
import math, time, sys

def float_to_exact_frac(val):
    n, d = float(val).as_integer_ratio()
    return Frac(n, d)

def exact_float64(fraction):
    """Return the float64 value that exactly equals the given Fraction, if possible.
    If not, return None."""
    f = float(fraction)
    if Frac(f) == fraction:
        return f
    return None

def scale_group_to_representable(ratios):
    """Given list of Fractions (the desired scales relative to base 1),
    find a base scale s_rep (as Fraction) such that for each r in ratios,
    s_rep * r is exactly representable as float64.
    Returns s_rep, list of float64 scales.
    """
    # Extract odd parts of denominators
    odd_parts = []
    for r in ratios:
        den = r.denominator
        # remove factors of 2
        odd = den
        while odd % 2 == 0:
            odd //= 2
        odd_parts.append(odd)
    # LCM of odd parts
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm_odd // math.gcd(lcm_odd, odd) * odd
    # Now we can set s_rep = lcm_odd * 2^k for some integer k.
    # We'll choose k to bring all scales into [1e-12, 1e12].
    # First, compute the scales if s_rep = lcm_odd.
    s_rep_base = Frac(lcm_odd, 1)
    scales_base = [s_rep_base * r for r in ratios]
    # These are integers? Not necessarily, but they are dyadic because lcm_odd * r = lcm_odd * (num/den). Since lcm_odd is multiple of odd part of den, lcm_odd/den is integer times power of 2? Actually den = odd * 2^a. lcm_odd/odd is integer. So lcm_odd/den = (lcm_odd/odd) / 2^a. So lcm_odd * r = num * (lcm_odd/odd) / 2^a. This is an integer divided by a power of 2, so dyadic.
    # Now we can multiply by 2^k to adjust magnitude.
    # Find the range of scales_base: min_s, max_s.
    min_s = min(scales_base)
    max_s = max(scales_base)
    # We want all in [1e-12, 1e12]. We can multiply by 2^k.
    # Let's find k such that min_s * 2^k >= 1e-12 and max_s * 2^k <= 1e12.
    # Also we need s_rep itself (lcm_odd * 2^k) to be exactly representable. Since lcm_odd is odd integer, if it fits in 53 bits, it's representable.
    # If lcm_odd > 2^53, we might have issues. Let's check.
    if lcm_odd >= 2**53:
        print(f"Warning: lcm_odd {lcm_odd} >= 2^53, may not be exactly representable.")
        # We can try to factor lcm_odd into a part that fits and a power of 2? But it's odd, so no.
        # We could choose s_rep = lcm_odd / (some factor) but then scales might not be dyadic.
        # As a fallback, we'll just use the closest float64 and hope it's close enough? No, exactness required.
        # We'll try to see if lcm_odd can be represented exactly as float64 despite >2^53? No, max exact integer is 2^53.
        # We'll need another approach: instead of lcm_odd, we can set s_rep = 1 and round scales to nearest float64? That won't be exact.
        # Let's check if lcm_odd is actually large.
        pass
    # Choose k: we want to center the scales around 1 maybe.
    # We can compute k = round(log2(1 / min_s)) but constrained.
    # For safety, let's just set k = 0 initially and check bounds. If out of bounds, adjust.
    k = 0
    while min_s * (2**k) < 1e-12:
        k += 1
    while max_s * (2**k) > 1e12:
        k -= 1
    s_rep = s_rep_base * (2**k)
    scales = [float(s_rep * r) for r in ratios]
    # Verify exactness
    for i, r in enumerate(ratios):
        f = scales[i]
        if Frac(f) != s_rep * r:
            # try to adjust k to make them exact? The issue might be that the integer part of s_rep * r doesn't fit in 53 bits.
            # We can reduce the integer by factoring out powers of 2.
            pass
    return float(s_rep), scales

# Let's first just load data and do L1 quickly.
t0 = time.time()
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

# For each group, we'll choose scales.
# We'll store for each unit: kind, group, scale (float64)
# We need arrays: a_kind[0, :], a_group[0, :], a_scale[0, :] and similarly for B.
# We'll fill them later.

# Let's first compute the actual scales for L1 using the representable method.
# For each group, we have ratios c_i = c_num/c_den.
# We'll choose s_rep to make all scales exactly representable and within [1e-12, 1e12].

def compute_group_scales(g_units):
    # g_units: list of units, first is defining
    ratios = [Frac(u['c_num'], u['c_den']) for u in g_units]
    # Find odd parts of denominators
    odd_parts = []
    for r in ratios:
        den = r.denominator
        odd = den
        while odd % 2 == 0:
            odd //= 2
        odd_parts.append(odd)
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm_odd // math.gcd(lcm_odd, odd) * odd
    # Check if lcm_odd is too large
    if lcm_odd >= 2**53:
        print(f"Warning: lcm_odd {lcm_odd} >= 2^53, may not be exactly representable.")
        # We'll try to reduce by dividing by common factors? Actually, we can represent s_rep as lcm_odd * 2^k, and lcm_odd is odd.
        # If lcm_odd > 2^53, we cannot represent it exactly as float64 integer. 
        # However, we can choose s_rep = lcm_odd / 2^p * 2^k? But then it's not an integer multiple of the odd part? Wait, s_rep must provide the odd factors. If we divide lcm_odd by something, we lose the odd factors, and then s_rep * r may not be dyadic.
        # So we need lcm_odd to be exactly representable. Is it possible that lcm_odd > 2^53? Let's see.
        pass
    # Choose k to bring scales into [1e-12, 1e12]
    s_rep_base = Frac(lcm_odd, 1)
    scales_base = [s_rep_base * r for r in ratios]
    min_s = min(scales_base)
    max_s = max(scales_base)
    # We want min_s * 2^k >= 1e-12 and max_s * 2^k <= 1e12
    k = 0
    # Increase k until min_s * 2^k >= 1e-12
    while float(min_s) * (2**k) < 1e-12:
        k += 1
    # Decrease k if max_s * 2^k > 1e12
    while float(max_s) * (2**k) > 1e12:
        k -= 1
    s_rep = s_rep_base * (2**k)
    # Now compute scales as float64
    scales_float = []
    for r in ratios:
        val = s_rep * r
        # val should be exactly representable because val = integer * 2^{something}
        f = float(val)
        # Verify exactness
        if Frac(f) != val:
            # Try to adjust by rounding? This shouldn't happen if val's odd part fits in 53 bits.
            # We can try to find a nearby float that is exact? No.
            # Let's see the issue.
            print(f"Scale not exact: val={val}, float={f}, exact_float={Frac(f)}")
            # We'll try to factor out powers of 2 from the integer part.
            pass
        scales_float.append(f)
    return float(s_rep), scales_float, lcm_odd

# We'll store scales for all L1 units.
# For each group, compute.
group_s1 = []
for g_idx, g_units in enumerate(groups1):
    s_rep, scales_f, lcm = compute_group_scales(g_units)
    group_s1.append(s_rep)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx
    # Also compute u1 = max(0, U_e) where U_e = U_def / s_rep (since e = z_def / s_rep)
    def_unit = g_units[0]
    U_def = Frac(def_unit['U_int'], M)  # actual upper bound of z
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_s1.append(u_val)  # but we need separate list for u values

# Wait, we need to store u for the group. Let's separate.
group_u1 = []
group_scales1 = []  # base scale for each group (float)
for g_idx, g_units in enumerate(groups1):
    s_rep, scales_f, lcm = compute_group_scales(g_units)
    group_scales1.append(s_rep)
    def_unit = g_units[0]
    U_def = Frac(def_unit['U_int'], M)
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx

print(f"L1 scales assigned. (time {time.time()-t0:.1f}s)")

# Now we need to build L1 output expressions for later layers.
# We'll represent L1 output as: for each unit, its actual output value = 
#   if kind 0: 0
#   if kind 1: sum_{j} (w[j]/M) * x_j + b/M
#   if kind 2: scale * g1[group]
# For layer 2, we need to combine these linearly.
# We'll use Fractions for the coefficients to maintain exactness.

# Build L1 expressions in a form easy to combine.
# We'll store a list of tuples: (type, data)
# type 0: zero
# type 1: linear, data = (x_coeffs (list 16 Fractions), const (Fraction))
# type 2: g1, data = (group_idx, scale (Fraction))

exprs1 = []
for u in units1:
    if u['kind'] == 0:
        exprs1.append(('zero', None))
    elif u['kind'] == 1:
        xc = [Frac(u['w'][j], M) for j in range(16)]
        const = Frac(u['b'], M)
        exprs1.append(('linear', (xc, const)))
    else:
        scale_frac = Frac(u['scale']).limit_denominator()  # but scale is exactly representable float, so we can get its exact Fraction
        # Actually u['scale'] is a float64 that exactly equals the intended rational. We can convert back to Fraction safely.
        scale_frac = Frac(u['scale'])
        exprs1.append(('g1', (u['group'], scale_frac)))

print(f"L1 exprs built. (time {time.time()-t0:.1f}s)")

# Now layer 2. We'll write a function to compute L2 pre-activation expression given W_row, b, and the 256 L1 exprs.
def compute_L2_expr(W_row, b, exprs_in, K1):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        typ = expr[0]
        if typ == 'zero':
            pass
        elif typ == 'linear':
            xc, c = expr[1]
            const += w_frac * c
            for i in range(16):
                x_c[i] += w_frac * xc[i]
        elif typ == 'g1':
            g_idx, scale = expr[1]
            g1_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c)

def bounds_L2(expr, u1):
    const, x_c, g1_c = expr
    L = const; U = const
    for c in x_c:
        abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(g1_c):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

# Process A L2
units2 = []
for i in range(256):
    expr = compute_L2_expr(A_W2_i[i], A_b2_i[i], exprs1[:256], K1)
    L, U = bounds_L2(expr, group_u1)
    if U <= 0: kind = 0
    elif L >= 0: kind = 1
    else: kind = 2
    units2.append({'src': 'A', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})
# Process B L2
for i in range(256):
    expr = compute_L2_expr(B_W2_i[i], B_b2_i[i], exprs1[256:], K1)
    L, U = bounds_L2(expr, group_u1)
    if U <= 0: kind = 0
    elif L >= 0: kind = 1
    else: kind = 2
    units2.append({'src': 'B', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})

kind2_2 = [u for u in units2 if u['kind'] == 2]
print(f"L2 kind2: {len(kind2_2)} (time {time.time()-t0:.1f}s)")

# Group L2 kind2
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
        g_idx = canons_to_g2[canon]
        groups2[g_idx].append(u)
    else:
        g_idx = len(groups2)
        groups2.append([u])
        canons_to_g2[canon] = g_idx

K2 = len(groups2)
print(f"L2 groups: {K2} (time {time.time()-t0:.1f}s)")

# For L2 groups, we need to compute ratios c and choose scales similarly.
# But first, compute the ratios for each unit relative to defining unit.
for g_idx, g_units in enumerate(groups2):
    def_unit = g_units[0]
    def_expr = def_unit['expr']
    coeffs_def = list(def_expr[1]) + def_expr[2] + [def_expr[0]]
    first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
    def_first = coeffs_def[first_i]
    for u in g_units:
        u_expr = u['expr']
        coeffs_u = list(u_expr[1]) + u_expr[2] + [u_expr[0]]
        u_first = coeffs_u[first_i]
        u['c'] = u_first / def_first  # Fraction

# Now choose scales for L2 groups.
group_u2 = []
group_scales2 = []
for g_idx, g_units in enumerate(groups2):
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    # We'll use the same scale_group_to_representable function but we need to define it properly.
    # Let's inline.
    odd_parts = []
    for r in ratios:
        den = r.denominator
        odd = den
        while odd % 2 == 0: odd //= 2
        odd_parts.append(odd)
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm_odd // math.gcd(lcm_odd, odd) * odd
    s_rep_base = Frac(lcm_odd, 1)
    scales_base = [s_rep_base * r for r in ratios]
    min_s = min(scales_base)
    max_s = max(scales_base)
    k = 0
    while float(min_s) * (2**k) < 1e-12: k += 1
    while float(max_s) * (2**k) > 1e12: k -= 1
    s_rep = s_rep_base * (2**k)
    # compute u2: u = max(0, U_def / s_rep)
    U_def = def_unit['U']  # Fraction
    U_e = U_def / s_rep
    u_val = max(Frac(0,1), U_e)
    group_u2.append(u_val)
    group_scales2.append(float(s_rep))
    scales_float = [float(s_rep * r) for r in ratios]
    for u, s in zip(g_units, scales_float):
        u['scale'] = s
        u['group'] = g_idx

print(f"L2 scales assigned. (time {time.time()-t0:.1f}s)")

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

print(f"L2 exprs built. (time {time.time()-t0:.1f}s)")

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
        if typ == 'zero':
            pass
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
    if U <= 0: kind = 0
    elif L >= 0: kind = 1
    else: kind = 2
    units3.append({'src': 'A', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})
for i in range(256):
    expr = compute_L3_expr(B_W3_i[i], B_b3_i[i], exprs2[256:], K1, K2)
    L, U = bounds_L3(expr, group_u1, group_u2)
    if U <= 0: kind = 0
    elif L >= 0: kind = 1
    else: kind = 2
    units3.append({'src': 'B', 'idx': i, 'expr': expr, 'L': L, 'U': U, 'kind': kind})

kind2_3 = [u for u in units3 if u['kind'] == 2]
print(f"L3 kind2: {len(kind2_3)} (time {time.time()-t0:.1f}s)")

# Group L3 kind2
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
        g_idx = canons_to_g3[canon]
        groups3[g_idx].append(u)
    else:
        g_idx = len(groups3)
        groups3.append([u])
        canons_to_g3[canon] = g_idx

K3 = len(groups3)
print(f"L3 groups: {K3} (time {time.time()-t0:.1f}s)")

# Scales for L3
for g_idx, g_units in enumerate(groups3):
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
group_scales3 = []
for g_idx, g_units in enumerate(groups3):
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    odd_parts = []
    for r in ratios:
        den = r.denominator
        odd = den
        while odd % 2 == 0: odd //= 2
        odd_parts.append(odd)
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm_odd // math.gcd(lcm_odd, odd) * odd
    s_rep_base = Frac(lcm_odd, 1)
    scales_base = [s_rep_base * r for r in ratios]
    min_s = min(scales_base)
    max_s = max(scales_base)
    k = 0
    while float(min_s) * (2**k) < 1e-12: k += 1
    while float(max_s) * (2**k) > 1e12: k -= 1
    s_rep = s_rep_base * (2**k)
    U_def = def_unit['U']
    U_e = U_def / s_rep
    u_val = max(Frac(0,1), U_e)
    group_u3.append(u_val)
    group_scales3.append(float(s_rep))
    scales_float = [float(s_rep * r) for r in ratios]
    for u, s in zip(g_units, scales_float):
        u['scale'] = s
        u['group'] = g_idx

print(f"L3 scales assigned. (time {time.time()-t0:.1f}s)")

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

print(f"L3 exprs built. (time {time.time()-t0:.1f}s)")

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
        if typ == 'zero':
            pass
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

print(f"Outputs computed. (time {time.time()-t0:.1f}s)")

# Check equality
const_A, x_A, g1_A, g2_A, g3_A = y_A
const_B, x_B, g1_B, g2_B, g3_B = y_B

all_zero = True
if const_A != const_B:
    all_zero = False
    print(f"const diff: {const_A - const_B}")
for i in range(16):
    if x_A[i] != x_B[i]:
        all_zero = False
        print(f"x[{i}] diff: {x_A[i] - x_B[i]}")
for k in range(K1):
    if g1_A[k] != g1_B[k]:
        all_zero = False
        print(f"g1[{k}] diff: {g1_A[k] - g1_B[k]}")
for k in range(K2):
    if g2_A[k] != g2_B[k]:
        all_zero = False
        print(f"g2[{k}] diff: {g2_A[k] - g2_B[k]}")
for k in range(K3):
    if g3_A[k] != g3_B[k]:
        all_zero = False
        print(f"g3[{k}] diff: {g3_A[k] - g3_B[k]}")

if all_zero:
    print("Output expressions IDENTICAL. Certificate valid.")
else:
    print("Output expressions DIFFER.")

print(f"Total time: {time.time()-t0:.1f}s")
