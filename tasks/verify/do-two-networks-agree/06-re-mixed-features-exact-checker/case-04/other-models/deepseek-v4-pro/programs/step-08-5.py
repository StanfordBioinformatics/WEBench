# WHY: Continue. Based on previous output, we'll decide if we need to adjust scales.
# We'll also compute the output expressions and check equality. If equality holds, we can try to submit with s_rep=1, but if scales are not exactly representable, the certificate will fail.
# Let's first compute the whole pipeline and check the output difference.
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
print(f"L1 groups: {K1}")

# Choose scales for L1 groups. For now, set s_rep = 1. We'll adjust later if needed.
# Compute u1 = max(0, U_int_rep / M) (since s_rep=1, e = z_rep / 1, U_e = U_rep = U_int_rep / M)
group_u1 = []
group_s1 = []  # base scale for each group (s_rep)
for g_idx, g_units in enumerate(groups1):
    rep = g_units[0]
    s_rep = Frac(1, 1)
    U_e = Frac(rep['U_int'], M)
    u_val = max(Frac(0,1), U_e)
    group_u1.append(u_val)
    group_s1.append(s_rep)
    # Assign scales to units
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        u['scale'] = s_rep * c
        u['group'] = g_idx

# Mapping unit to group
unit_to_g1 = {}
for g_idx, g_units in enumerate(groups1):
    for u in g_units:
        unit_to_g1[(u['src'], u['idx'])] = g_idx

# Build L1 output expressions
exprs1 = []
for u in units1:
    expr = {'const': Frac(0,1), 'x': [Frac(0,1)]*16, 'g1': [Frac(0,1)]*K1}
    if u['kind'] == 0:
        pass
    elif u['kind'] == 1:
        for j in range(16): expr['x'][j] = Frac(u['w'][j], M)
        expr['const'] = Frac(u['b'], M)
    else:
        g_idx = u['group']
        expr['g1'][g_idx] = u['scale']
    exprs1.append(expr)

# Layer 2
def combine_linear(W_row, b, exprs_in, K_prev):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g_c = [Frac(0,1)]*K_prev
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        const += w_frac * expr['const']
        for i in range(16): x_c[i] += w_frac * expr['x'][i]
        for k in range(K_prev): g_c[k] += w_frac * expr['g1'][k]  # Note: key is 'g1' for layer1 outputs
    return {'const': const, 'x': x_c, 'g': g_c}

def compute_bounds(expr, u_prev):
    const = expr['const']
    L = const; U = const
    for c in expr['x']: abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(expr['g']):
        if c > 0: U += c * u_prev[k]
        elif c < 0: L += c * u_prev[k]
    return L, U

exprs_A1 = exprs1[:256]; exprs_B1 = exprs1[256:]
units2 = []
for i in range(256):
    expr = combine_linear(A_W2_i[i], A_b2_i[i], exprs_A1, K1)
    units2.append({'src': 'A', 'idx': i, 'expr': expr})
for i in range(256):
    expr = combine_linear(B_W2_i[i], B_b2_i[i], exprs_B1, K1)
    units2.append({'src': 'B', 'idx': i, 'expr': expr})

for u in units2:
    L, U = compute_bounds(u['expr'], group_u1)
    u['L'] = L; u['U'] = U
    if U <= 0: u['kind'] = 0
    elif L >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_2 = [u for u in units2 if u['kind'] == 2]
print(f"L2 kind2: {len(kind2_2)}")

# Group L2 kind2 using canonical form on the full expression vector
def canonical_form(expr, K_prev):
    coeffs = expr['x'] + expr['g'] + [expr['const']]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(coeff / divisor for coeff in coeffs)
    return None

groups2 = []
canon_to_g2 = {}
for u in kind2_2:
    canon = canonical_form(u['expr'], K1)
    if canon is None: continue
    if canon in canons_to_g2:
        g_idx = canons_to_g2[canon]
        groups2[g_idx].append(u)
    else:
        g_idx = len(groups2)
        groups2.append([u])
        canons_to_g2[canon] = g_idx

K2 = len(groups2)
print(f"L2 groups: {K2}")

# Assign scales for L2 groups (s_rep=1)
group_u2 = []
group_s2 = []
for g_idx, g_units in enumerate(groups2):
    def_unit = g_units[0]
    # find ratio for other units
    coeffs_def = def_unit['expr']['x'] + def_unit['expr']['g'] + [def_unit['expr']['const']]
    first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
    def_first = coeffs_def[first_i]
    for u in g_units:
        coeffs_u = u['expr']['x'] + u['expr']['g'] + [u['expr']['const']]
        u_first = coeffs_u[first_i]
        u['c'] = u_first / def_first
    s_rep = Frac(1, 1)
    U_e = def_unit['U']  # U of actual pre-activation
    u_val = max(Frac(0,1), U_e)
    group_u2.append(u_val)
    group_s2.append(s_rep)
    for u in g_units:
        u['scale'] = s_rep * u['c']
        u['group'] = g_idx

# Build L2 output expressions
unit_to_g2 = {}
for g_idx, g_units in enumerate(groups2):
    for u in g_units:
        unit_to_g2[(u['src'], u['idx'])] = g_idx

exprs2 = []
for u in units2:
    expr = {'const': Frac(0,1), 'x': [Frac(0,1)]*16, 
            'g1': [Frac(0,1)]*K1, 'g2': [Frac(0,1)]*K2}
    if u['kind'] == 0:
        pass
    elif u['kind'] == 1:
        for j in range(16): expr['x'][j] = u['expr']['x'][j]
        for k in range(K1): expr['g1'][k] = u['expr']['g'][k]
        expr['const'] = u['expr']['const']
    else:
        g_idx = u['group']
        expr['g2'][g_idx] = u['scale']
    exprs2.append(expr)

# Layer 3
def combine_linear_L3(W_row, b, exprs_in):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        const += w_frac * expr['const']
        for i in range(16): x_c[i] += w_frac * expr['x'][i]
        for k in range(K1): g1_c[k] += w_frac * expr['g1'][k]
        for k in range(K2): g2_c[k] += w_frac * expr['g2'][k]
    return {'const': const, 'x': x_c, 'g1': g1_c, 'g2': g2_c}

def compute_bounds_L3(expr, u1, u2):
    L = expr['const']; U = expr['const']
    for c in expr['x']: abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(expr['g1']):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    for k, c in enumerate(expr['g2']):
        if c > 0: U += c * u2[k]
        elif c < 0: L += c * u2[k]
    return L, U

exprs_A2 = exprs2[:256]; exprs_B2 = exprs2[256:]
units3 = []
for i in range(256):
    expr = combine_linear_L3(A_W3_i[i], A_b3_i[i], exprs_A2)
    units3.append({'src': 'A', 'idx': i, 'expr': expr})
for i in range(256):
    expr = combine_linear_L3(B_W3_i[i], B_b3_i[i], exprs_B2)
    units3.append({'src': 'B', 'idx': i, 'expr': expr})

for u in units3:
    L, U = compute_bounds_L3(u['expr'], group_u1, group_u2)
    u['L'] = L; u['U'] = U
    if U <= 0: u['kind'] = 0
    elif L >= 0: u['kind'] = 1
    else: u['kind'] = 2

kind2_3 = [u for u in units3 if u['kind'] == 2]
print(f"L3 kind2: {len(kind2_3)}")

# Group L3 kind2
def canonical_form_L3(expr):
    coeffs = expr['x'] + expr['g1'] + expr['g2'] + [expr['const']]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(coeff / divisor for coeff in coeffs)
    return None

groups3 = []
canon_to_g3 = {}
for u in kind2_3:
    canon = canonical_form_L3(u['expr'])
    if canon is None: continue
    if canon in canons_to_g3:
        g_idx = canons_to_g3[canon]
        groups3[g_idx].append(u)
    else:
        g_idx = len(groups3)
        groups3.append([u])
        canons_to_g3[canon] = g_idx

K3 = len(groups3)
print(f"L3 groups: {K3}")

# Assign scales for L3 groups
group_u3 = []
group_s3 = []
for g_idx, g_units in enumerate(groups3):
    def_unit = g_units[0]
    coeffs_def = def_unit['expr']['x'] + def_unit['expr']['g1'] + def_unit['expr']['g2'] + [def_unit['expr']['const']]
    first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
    def_first = coeffs_def[first_i]
    for u in g_units:
        coeffs_u = u['expr']['x'] + u['expr']['g1'] + u['expr']['g2'] + [u['expr']['const']]
        u_first = coeffs_u[first_i]
        u['c'] = u_first / def_first
    s_rep = Frac(1, 1)
    U_e = def_unit['U']
    u_val = max(Frac(0,1), U_e)
    group_u3.append(u_val)
    group_s3.append(s_rep)
    for u in g_units:
        u['scale'] = s_rep * u['c']
        u['group'] = g_idx

# Build L3 output expressions
unit_to_g3 = {}
for g_idx, g_units in enumerate(groups3):
    for u in g_units:
        unit_to_g3[(u['src'], u['idx'])] = g_idx

exprs3 = []
for u in units3:
    expr = {'const': Frac(0,1), 'x': [Frac(0,1)]*16, 
            'g1': [Frac(0,1)]*K1, 'g2': [Frac(0,1)]*K2, 'g3': [Frac(0,1)]*K3}
    if u['kind'] == 0:
        pass
    elif u['kind'] == 1:
        for j in range(16): expr['x'][j] = u['expr']['x'][j]
        for k in range(K1): expr['g1'][k] = u['expr']['g1'][k]
        for k in range(K2): expr['g2'][k] = u['expr']['g2'][k]
        expr['const'] = u['expr']['const']
    else:
        g_idx = u['group']
        expr['g3'][g_idx] = u['scale']
    exprs3.append(expr)

# Output layer
def compute_output(W_row, b, exprs_in):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    g3_c = [Frac(0,1)]*K3
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        const += w_frac * expr['const']
        for i in range(16): x_c[i] += w_frac * expr['x'][i]
        for k in range(K1): g1_c[k] += w_frac * expr['g1'][k]
        for k in range(K2): g2_c[k] += w_frac * expr['g2'][k]
        for k in range(K3): g3_c[k] += w_frac * expr['g3'][k]
    return {'const': const, 'x': x_c, 'g1': g1_c, 'g2': g2_c, 'g3': g3_c}

y_A_expr = compute_output(A_W4_i[0], A_b4_i[0], exprs3[:256])
y_B_expr = compute_output(B_W4_i[0], B_b4_i[0], exprs3[256:])

print("Checking output identity...")
diff_const = y_A_expr['const'] - y_B_expr['const']
all_zero = diff_const == 0
if not all_zero: print(f"const diff: {diff_const}")
for i in range(16):
    d = y_A_expr['x'][i] - y_B_expr['x'][i]
    if d != 0:
        all_zero = False
        print(f"x[{i}] diff: {d}")
for k in range(K1):
    d = y_A_expr['g1'][k] - y_B_expr['g1'][k]
    if d != 0:
        all_zero = False
        print(f"g1[{k}] diff: {d}")
for k in range(K2):
    d = y_A_expr['g2'][k] - y_B_expr['g2'][k]
    if d != 0:
        all_zero = False
        print(f"g2[{k}] diff: {d}")
for k in range(K3):
    d = y_A_expr['g3'][k] - y_B_expr['g3'][k]
    if d != 0:
        all_zero = False
        print(f"g3[{k}] diff: {d}")

if all_zero:
    print("Output expressions IDENTICAL. Certificate seems valid.")
else:
    print("Output expressions DIFFER.")
