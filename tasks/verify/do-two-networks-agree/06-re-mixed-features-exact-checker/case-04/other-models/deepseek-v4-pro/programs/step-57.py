# WHY: Build the certificate with proper scale selection for each group, ensuring exact float64 representability.
import numpy as np
from fractions import Fraction as Frac
import math, time

t0 = time.time()

def gcd(a, b):
    while b: a, b = b, a % b
    return a

def lcm(a, b):
    return a // gcd(a, b) * b

def make_scales_exact(ratios, target_range=(1e-12, 1e12)):
    """Return (s_rep_float, list of scale floats) such that all scales are exactly representable as float64."""
    # Compute odd parts of denominators
    odd_parts = []
    for r in ratios:
        den = r.denominator
        odd = den
        while odd % 2 == 0:
            odd //= 2
        odd_parts.append(odd)
    lcm_odd = 1
    for odd in odd_parts:
        lcm_odd = lcm(lcm_odd, odd)
    # Try s_rep = lcm_odd * 2^k for k in range
    best_s_rep = None
    best_scales = None
    for k in range(-100, 101):
        if k >= 0:
            s_rep = Frac(lcm_odd * (2**k), 1)
        else:
            s_rep = Frac(lcm_odd, 2**(-k))
        scales = []
        ok = True
        for r in ratios:
            val = s_rep * r
            # val is dyadic, so float() should be exact
            f = float(val)
            if Frac(f) != val:
                # not exact (should not happen if val is dyadic and integer part fits 53 bits)
                # try manual construction
                num = val.numerator
                den = val.denominator
                twos = 0
                while num % 2 == 0:
                    num //= 2; twos += 1
                log2_den = den.bit_length() - 1
                exp = twos - log2_den
                if num < 2**53:
                    f = float(num) * (2.0 ** exp)
                else:
                    ok = False
                    break
            if not (target_range[0] <= f <= target_range[1]):
                ok = False
                break
            scales.append(f)
        if ok:
            s_rep_f = float(s_rep)
            if Frac(s_rep_f) != s_rep:
                # ensure s_rep is exactly representable
                num = s_rep.numerator
                den = s_rep.denominator
                twos = 0
                while num % 2 == 0:
                    num //= 2; twos += 1
                log2_den = den.bit_length() - 1
                exp = twos - log2_den
                if num < 2**53:
                    s_rep_f = float(num) * (2.0 ** exp)
                else:
                    continue
            return s_rep_f, scales
    # Fallback: use s_rep = 1, scales = float(r) (may not be exact)
    return 1.0, [float(r) for r in ratios]

# Load arrays
arrays = {k: W[k] for k in W.keys()}
M = 1
for arr in arrays.values():
    for v in arr.flatten():
        if v == 0: continue
        n, d = float(v).as_integer_ratio()
        if d > M: M = d

def to_int(v): return 0 if v==0 else int(float(v).as_integer_ratio()[0] * (M // float(v).as_integer_ratio()[1]))
def mat_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1 = mat_int(arrays['A_W1']); A_b1 = vec_int(arrays['A_b1'])
A_W2 = mat_int(arrays['A_W2']); A_b2 = vec_int(arrays['A_b2'])
A_W3 = mat_int(arrays['A_W3']); A_b3 = vec_int(arrays['A_b3'])
A_W4 = mat_int(arrays['A_W4']); A_b4 = vec_int(arrays['A_b4'])
B_W1 = mat_int(arrays['B_W1']); B_b1 = vec_int(arrays['B_b1'])
B_W2 = mat_int(arrays['B_W2']); B_b2 = vec_int(arrays['B_b2'])
B_W3 = mat_int(arrays['B_W3']); B_b3 = vec_int(arrays['B_b3'])
B_W4 = mat_int(arrays['B_W4']); B_b4 = vec_int(arrays['B_b4'])

print(f"M = {M}")

# Classification function
def classify_layer(W, b):
    kinds = []; bounds = []
    for i in range(len(W)):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L = bi - sum_abs; U = bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

# Layer 1
A_k1, A_bnd1 = classify_layer(A_W1, A_b1)
B_k1, B_bnd1 = classify_layer(B_W1, B_b1)

# Grouping L1: combine A and B units, order A then B
units1 = []
for i in range(256):
    units1.append({'src': 'A', 'idx': i, 'w': A_W1[i], 'b': A_b1[i], 'kind': A_k1[i], 'L_int': A_bnd1[i][0], 'U_int': A_bnd1[i][1]})
for j in range(256):
    units1.append({'src': 'B', 'idx': j, 'w': B_W1[j], 'b': B_b1[j], 'kind': B_k1[j], 'L_int': B_bnd1[j][0], 'U_int': B_bnd1[j][1]})

kind2_1 = [u for u in units1 if u['kind'] == 2]

def is_pos_prop_int(v, w):
    # v, w are lists of 17 ints (16 weights + bias)
    for i in range(17):
        if v[i] != 0:
            if (v[i] > 0 and w[i] <= 0) or (v[i] < 0 and w[i] >= 0): return False, None
            num, den = w[i], v[i]
            if den < 0: num, den = -num, -den
            for j in range(17):
                if w[j] * v[i] != w[i] * v[j]: return False, None
            return True, (num, den)
    return False, None

groups1 = []
group_repr1 = []
for u in kind2_1:
    v = u['w'] + [u['b']]
    placed = False
    for g_idx, rep_v in enumerate(group_repr1):
        ok, ratio = is_pos_prop_int(rep_v, v)
        if ok:
            groups1[g_idx].append(u)
            u['c_num'], u['c_den'] = ratio
            placed = True; break
    if not placed:
        groups1.append([u])
        group_repr1.append(v)
        u['c_num'], u['c_den'] = 1, 1

K1 = len(groups1)
print(f"L1 groups: {K1}")

# Assign scales for L1 groups
group_u1 = []
for g_idx, g_units in enumerate(groups1):
    def_unit = g_units[0]  # first in order
    ratios = [Frac(u['c_num'], u['c_den']) for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    # u = max(0, U_def / s_rep)
    U_def = Frac(def_unit['U_int'], M)
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx

print("L1 scales assigned.")

# Build L1 output expressions
# For each unit in order A0..A255, B0..B255
exprs1 = []
for u in units1:
    if u['kind'] == 0:
        exprs1.append(('zero', None))
    elif u['kind'] == 1:
        xc = [Frac(u['w'][j], M) for j in range(16)]
        const = Frac(u['b'], M)
        exprs1.append(('lin', (xc, const)))
    else:
        exprs1.append(('g1', (u['group'], Frac(u['scale']))))

# Layer 2: compute pre-activation expressions
def compute_L2(W_row, b, exprs_in, K1):
    const = Frac(b, M)
    xc = [Frac(0,1)]*16
    gc = [Frac(0,1)]*K1
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            cc, xx = ex[1]
            const += w * cc
            for i in range(16): xc[i] += w * xx[i]
        elif ex[0] == 'g1':
            gi, ss = ex[1]
            gc[gi] += w * ss
    return (const, xc, gc)

def bounds_L2(expr, u1):
    const, xc, gc = expr
    L = U = const
    for c in xc: a = abs(c); L -= a; U += a
    for k, c in enumerate(gc):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

# A L2
A_ex2 = [compute_L2(A_W2[i], A_b2[i], exprs1[:256], K1) for i in range(256)]
A_bnd2 = [bounds_L2(e, group_u1) for e in A_ex2]
A_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd2]
# B L2
B_ex2 = [compute_L2(B_W2[j], B_b2[j], exprs1[256:], K1) for j in range(256)]
B_bnd2 = [bounds_L2(e, group_u1) for e in B_ex2]
B_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd2]

# Combine units for L2
units2 = []
for i in range(256):
    units2.append({'src': 'A', 'idx': i, 'expr': A_ex2[i], 'kind': A_k2[i], 'L': A_bnd2[i][0], 'U': A_bnd2[i][1]})
for j in range(256):
    units2.append({'src': 'B', 'idx': j, 'expr': B_ex2[j], 'kind': B_k2[j], 'L': B_bnd2[j][0], 'U': B_bnd2[j][1]})

kind2_2 = [u for u in units2 if u['kind'] == 2]
print(f"L2 kind2: {len(kind2_2)}")

# Group L2 kind2 using canonical form
def canonical_L2(expr, K1):
    const, xc, gc = expr
    coeffs = list(xc) + gc + [const]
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
        groups2[canon_to_g2[canon]].append(u)
    else:
        canons_to_g2[canon] = len(groups2)
        groups2.append([u])

K2 = len(groups2)
print(f"L2 groups: {K2}")

# For each group, compute ratios relative to first unit (defining)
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

# Assign scales for L2 groups
group_u2 = []
for g_idx, g_units in enumerate(groups2):
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    U_def = def_unit['U']
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u2.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx

print("L2 scales assigned.")

# Build L2 output expressions
exprs2 = []
for u in units2:
    if u['kind'] == 0:
        exprs2.append(('zero', None))
    elif u['kind'] == 1:
        exprs2.append(('lin', u['expr']))
    else:
        exprs2.append(('g2', (u['group'], Frac(u['scale']))))

# Layer 3
def compute_L3(W_row, b, exprs_in, K1, K2):
    const = Frac(b, M)
    xc = [Frac(0,1)]*16
    g1c = [Frac(0,1)]*K1
    g2c = [Frac(0,1)]*K2
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            cc, xx, gc1 = ex[1]
            const += w * cc
            for i in range(16): xc[i] += w * xx[i]
            for k in range(K1): g1c[k] += w * gc1[k]
        elif ex[0] == 'g2':
            gi, ss = ex[1]
            g2c[gi] += w * ss
    return (const, xc, g1c, g2c)

def bounds_L3(expr, u1, u2):
    const, xc, g1c, g2c = expr
    L = U = const
    for c in xc: a = abs(c); L -= a; U += a
    for k, c in enumerate(g1c):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    for k, c in enumerate(g2c):
        if c > 0: U += c * u2[k]
        elif c < 0: L += c * u2[k]
    return L, U

A_ex3 = [compute_L3(A_W3[i], A_b3[i], exprs2[:256], K1, K2) for i in range(256)]
A_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in A_ex3]
A_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd3]
B_ex3 = [compute_L3(B_W3[j], B_b3[j], exprs2[256:], K1, K2) for j in range(256)]
B_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in B_ex3]
B_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd3]

units3 = []
for i in range(256):
    units3.append({'src': 'A', 'idx': i, 'expr': A_ex3[i], 'kind': A_k3[i], 'L': A_bnd3[i][0], 'U': A_bnd3[i][1]})
for j in range(256):
    units3.append({'src': 'B', 'idx': j, 'expr': B_ex3[j], 'kind': B_k3[j], 'L': B_bnd3[j][0], 'U': B_bnd3[j][1]})

kind2_3 = [u for u in units3 if u['kind'] == 2]
print(f"L3 kind2: {len(kind2_3)}")

def canonical_L3(expr, K1, K2):
    const, xc, g1c, g2c = expr
    coeffs = list(xc) + g1c + g2c + [const]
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
        groups3[canon_to_g3[canon]].append(u)
    else:
        canons_to_g3[canon] = len(groups3)
        groups3.append([u])

K3 = len(groups3)
print(f"L3 groups: {K3}")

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
for g_idx, g_units in enumerate(groups3):
    def_unit = g_units[0]
    ratios = [u['c'] for u in g_units]
    s_rep, scales_f = make_scales_exact(ratios)
    U_def = def_unit['U']
    U_e = U_def / Frac(s_rep)
    u_val = max(Frac(0,1), U_e)
    group_u3.append(u_val)
    for u, s in zip(g_units, scales_f):
        u['scale'] = s
        u['group'] = g_idx

print("L3 scales assigned.")

# Build L3 output expressions
exprs3 = []
for u in units3:
    if u['kind'] == 0:
        exprs3.append(('zero', None))
    elif u['kind'] == 1:
        exprs3.append(('lin', u['expr']))
    else:
        exprs3.append(('g3', (u['group'], Frac(u['scale']))))

# Output layer
def compute_out(W_row, b, exprs_in, K1, K2, K3):
    const = Frac(b, M)
    xc = [Frac(0,1)]*16
    g1c = [Frac(0,1)]*K1
    g2c = [Frac(0,1)]*K2
    g3c = [Frac(0,1)]*K3
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            cc, xx, gc1, gc2 = ex[1]
            const += w * cc
            for i in range(16): xc[i] += w * xx[i]
            for k in range(K1): g1c[k] += w * gc1[k]
            for k in range(K2): g2c[k] += w * gc2[k]
        elif ex[0] == 'g3':
            gi, ss = ex[1]
            g3c[gi] += w * ss
    return (const, xc, g1c, g2c, g3c)

yA = compute_out(A_W4[0], A_b4[0], exprs3[:256], K1, K2, K3)
yB = compute_out(B_W4[0], B_b4[0], exprs3[256:], K1, K2, K3)

cA, xA, g1A, g2A, g3A = yA
cB, xB, g1B, g2B, g3B = yB
all_eq = True
if cA != cB: all_eq = False; print("const diff:", cA - cB)
for i in range(16):
    if xA[i] != xB[i]: all_eq = False; print(f"x[{i}] diff:", xA[i] - xB[i])
for k in range(K1):
    if g1A[k] != g1B[k]: all_eq = False; print(f"g1[{k}] diff:", g1A[k] - g1B[k])
for k in range(K2):
    if g2A[k] != g2B[k]: all_eq = False; print(f"g2[{k}] diff:", g2A[k] - g2B[k])
for k in range(K3):
    if g3A[k] != g3B[k]: all_eq = False; print(f"g3[{k}] diff:", g3A[k] - g3B[k])

if all_eq:
    print("Outputs identical!")
else:
    print("Outputs differ!")

# Build certificate arrays
a_kind = np.zeros((3, 256)); a_group = np.zeros((3, 256)); a_scale = np.ones((3, 256))
b_kind = np.zeros((3, 256)); b_group = np.zeros((3, 256)); b_scale = np.ones((3, 256))

def fill_layer(units_list, layer_idx):
    for u in units_list:
        if u['src'] == 'A':
            k_arr, g_arr, s_arr = a_kind, a_group, a_scale
            i = u['idx']
        else:
            k_arr, g_arr, s_arr = b_kind, b_group, b_scale
            i = u['idx']
        k_arr[layer_idx, i] = u['kind']
        if u['kind'] == 2:
            g_arr[layer_idx, i] = u['group']
            s_arr[layer_idx, i] = u['scale']
        else:
            g_arr[layer_idx, i] = 0.0
            s_arr[layer_idx, i] = 1.0

fill_layer(units1, 0)
fill_layer(units2, 1)
fill_layer(units3, 2)

verdict = np.array([1.0] if all_eq else [0.0])
x = np.zeros(16)
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
print(f"K1={K1}, K2={K2}, K3={K3}")
print(f"Time: {time.time()-t0:.1f}s")
