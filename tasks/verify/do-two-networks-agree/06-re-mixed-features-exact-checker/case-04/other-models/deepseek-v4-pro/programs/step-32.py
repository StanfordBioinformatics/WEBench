# WHY: Debug layer 2 grouping to find why cross-network groups are missing.
import numpy as np
from fractions import Fraction as Frac
import math

def exact_float(frac):
    f = float(frac)
    if Frac(f) == frac: return f
    return None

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
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])

# Layer 1 (simplified, just to get K1 and exprs1)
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

# Assign scales s_rep=1
group_u1 = []
for g_idx, g_units in enumerate(groups1):
    def_unit = g_units[0]
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        f = exact_float(c)
        if f is None: f = float(c)
        u['scale'] = f
        u['group'] = g_idx
    U_def = Frac(def_unit['U_int'], M)
    U_e = U_def / Frac(1)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)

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

# Layer 2 (A and B separately)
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
print(f"L2 kind2 total: {len(kind2_2)}")

# Compute canonical forms for all kind2 units
def canonical_L2(expr, K1):
    const, x_c, g1_c = expr
    coeffs = list(x_c) + g1_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(c / divisor for c in coeffs)
    return None

# Build mapping from canonical to list of units
canon_to_units = {}
for u in kind2_2:
    canon = canonical_L2(u['expr'], K1)
    if canon is None: continue
    if canon not in canons_to_units:
        canons_to_units[canon] = []
    canons_to_units[canon].append(u)

# Check for each canon, does it contain both A and B units?
mixed = 0
only_A = 0
only_B = 0
for canon, ulist in canons_to_units.items():
    has_A = any(u['src'] == 'A' for u in ulist)
    has_B = any(u['src'] == 'B' for u in ulist)
    if has_A and has_B:
        mixed += 1
    elif has_A:
        only_A += 1
    elif has_B:
        only_B += 1

print(f"Canon groups: mixed={mixed}, only_A={only_A}, only_B={only_B}")

# Now, we need to check if any A unit has a corresponding B unit that should be in the same group but isn't.
# Since the networks are equivalent, for each A unit there should be a B unit with the same function.
# We can try to find for each A unit, a B unit with identical pre-activation expression.
# Let's do a pairwise comparison for a subset.
print("Comparing A and B units for equality...")
# We'll just check if any A unit has exactly the same coefficient vector as a B unit.
A_exprs = [u for u in kind2_2 if u['src'] == 'A']
B_exprs = [u for u in kind2_2 if u['src'] == 'B']
# Build a set of B canonical forms
B_canons = {}
for u in B_exprs:
    canon = canonical_L2(u['expr'], K1)
    if canon is not None:
        B_canons[canon] = u

matched = 0
unmatched = 0
for u_A in A_exprs:
    canon_A = canonical_L2(u_A['expr'], K1)
    if canon_A is None: continue
    if canon_A in B_canons:
        matched += 1
    else:
        unmatched += 1
print(f"A units: matched={matched}, unmatched={unmatched}")
# Similarly for B
matched_B = 0
unmatched_B = 0
A_canons = {}
for u in A_exprs:
    canon = canonical_L2(u['expr'], K1)
    if canon is not None:
        A_canons[canon] = u
for u_B in B_exprs:
    canon_B = canonical_L2(u_B['expr'], K1)
    if canon_B is None: continue
    if canon_B in A_canons:
        matched_B += 1
    else:
        unmatched_B += 1
print(f"B units: matched={matched_B}, unmatched={unmatched_B}")

# If there are unmatched, that means some units have no counterpart. That could be legitimate if one network has extra units that are always zero or duplicate.
# But we need to check if those unmatched units actually affect the output.
