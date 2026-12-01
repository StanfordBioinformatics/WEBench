# WHY: Run the full certificate construction with timing and progress.
import numpy as np
from fractions import Fraction as Frac
import math, time

t0 = time.time()
arrays = {k: W[k] for k in W.keys()}
max_denom = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > max_denom: max_denom = d
M = max_denom
print(f"M={M} log2={math.log2(M)}")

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

print("Weights loaded and scaled to ints.")

# Layer 1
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
print(f"L1 groups: {K1} (time {time.time()-t0:.1f}s)")

# For L1, we'll set s_rep = 1 for all groups for now.
# Compute u1 and assign scales.
group_u1 = []
for g_idx, g_units in enumerate(groups1):
    rep = g_units[0]
    U_e = Frac(rep['U_int'], M)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        u['scale'] = c  # s_rep=1
        u['group'] = g_idx

# Build L1 output expressions (as dicts of Fractions)
# For efficiency, we can store expressions as tuples of Fractions? We'll keep dicts.
exprs1 = []
for u in units1:
    if u['kind'] == 0:
        exprs1.append(('zero', None))
    elif u['kind'] == 1:
        xc = tuple(Frac(u['w'][j], M) for j in range(16))
        const = Frac(u['b'], M)
        exprs1.append(('linear', (xc, const)))
    else:
        g_idx = u['group']
        scale = u['scale']
        exprs1.append(('g1', (g_idx, scale)))

print(f"L1 exprs built. (time {time.time()-t0:.1f}s)")

# Layer 2: we need to compute pre-activation expressions.
# For each unit, we sum over its network's L1 outputs.
# We'll represent expressions as: x coefficients (list 16 Fractions), g1 coefficients (list K1 Fractions), const.
# We'll compute them using integer weights and the L1 output types.
# Since L1 outputs are either zero, linear in x, or scale*g1, we can accumulate efficiently.

def compute_L2_expr(W_row, b, exprs_in, K1):
    # W_row: list of 256 ints
    # exprs_in: list of 256 L1 expressions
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

# Assign scales for L2 groups
group_u2 = []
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
        u['c'] = u_first / def_first
    s_rep = Frac(1,1)
    U_e = def_unit['U']
    u_val = max(Frac(0,1), U_e)
    group_u2.append(u_val)
    for u in g_units:
        u['scale'] = s_rep * u['c']
        u['group'] = g_idx

# Build L2 output expressions (similar to L1)
exprs2 = []
for u in units2:
    if u['kind'] == 0:
        exprs2.append(('zero', None))
    elif u['kind'] == 1:
        exprs2.append(('linear', u['expr']))
    else:
        exprs2.append(('g2', (u['group'], u['scale'])))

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
            c, xc, gc1 = expr[1]  # careful: L2 linear expr is (const, x_c, g1_c)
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

# Assign scales for L3 groups
group_u3 = []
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
    s_rep = Frac(1,1)
    U_e = def_unit['U']
    u_val = max(Frac(0,1), U_e)
    group_u3.append(u_val)
    for u in g_units:
        u['scale'] = s_rep * u['c']
        u['group'] = g_idx

# Build L3 output expressions
exprs3 = []
for u in units3:
    if u['kind'] == 0:
        exprs3.append(('zero', None))
    elif u['kind'] == 1:
        exprs3.append(('linear', u['expr']))
    else:
        exprs3.append(('g3', (u['group'], u['scale'])))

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
            c, xc, gc1, gc2 = expr[1]  # L3 linear expr: (const, x_c, g1_c, g2_c)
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
