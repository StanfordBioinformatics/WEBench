# WHY: Complete the matching for all layers and build the certificate arrays.
import numpy as np
from fractions import Fraction as Frac
import math

arrays = {k: W[k] for k in W.keys()}
M = 16384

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

# Classify L1
def classify_L1(W, b):
    kinds = []; bounds = []
    for i in range(256):
        w = W[i]; b_ = b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L = b_ - sum_abs; U = b_ + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_kinds1, A_bounds1 = classify_L1(A_W1_i, A_b1_i)
B_kinds1, B_bounds1 = classify_L1(B_W1_i, B_b1_i)

def is_exact(wA, bA, wB, bB):
    return wA == wB and bA == bB

def is_pos_prop(wA, bA, wB, bB):
    for j in range(16):
        if wA[j] != 0:
            c_num = wB[j]; c_den = wA[j]
            if c_den < 0: c_num = -c_num; c_den = -c_den
            if c_num <= 0: return False, None
            for k in range(16):
                if wB[k] * wA[j] != wA[k] * wB[j]:
                    return False, None
            if bB * wA[j] != bA * wB[j]:
                return False, None
            return True, (c_num, c_den)
    return False, None

# Match L1
matched_B = [False]*256
A_to_B = [None]*256
B_to_A = [None]*256
# For kind 1: exact match
for i in range(256):
    if A_kinds1[i] == 1:
        for j in range(256):
            if B_kinds1[j] == 1 and not matched_B[j] and is_exact(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j]):
                A_to_B[i] = j; B_to_A[j] = i; matched_B[j] = True; break
# For kind 2: proportional
for i in range(256):
    if A_kinds1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 2 and not matched_B[j]:
                ok, ratio = is_pos_prop(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j])
                if ok: A_to_B[i] = j; B_to_A[j] = i; matched_B[j] = True; break
# For kind 0
for i in range(256):
    if A_kinds1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 0 and not matched_B[j]:
                A_to_B[i] = j; B_to_A[j] = i; matched_B[j] = True; break
# Remaining unmatched: try to match any remaining
for i in range(256):
    if A_to_B[i] is None:
        for j in range(256):
            if not matched_B[j]:
                A_to_B[i] = j; B_to_A[j] = i; matched_B[j] = True; break

print(f"L1 matched A: {sum(1 for x in A_to_B if x is not None)}/256")
print(f"L1 matched B: {sum(1 for x in B_to_A if x is not None)}/256")

# Now assign groups for L1. For each matched pair, if both kind 2, create a group with A as defining unit (scale 1), B scale = c. If kind 1, they don't need group (kind 1). If kind 0, no group.
# For unmatched, create own group.
a_kind = np.zeros((3, 256)); a_group = np.zeros((3, 256)); a_scale = np.ones((3, 256))
b_kind = np.zeros((3, 256)); b_group = np.zeros((3, 256)); b_scale = np.ones((3, 256))

# Fill layer 1 kinds
for i in range(256):
    a_kind[0,i] = A_kinds1[i]
    b_kind[0,i] = B_kinds1[i]

# Group assignment L1
group_id = 0
group_u1 = []
for i in range(256):
    if A_kinds1[i] == 2:
        j = A_to_B[i]
        if j is not None and B_kinds1[j] == 2:
            # matched pair
            ok, (num, den) = is_pos_prop(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j])
            if ok:
                c = Frac(num, den)
            else:
                c = Frac(1,1)  # fallback, should not happen
            a_group[0,i] = group_id
            a_scale[0,i] = 1.0
            b_group[0,j] = group_id
            b_scale[0,j] = float(c)
            U_def = Frac(A_bounds1[i][1], M)
            u_val = max(Frac(0,1), U_def)
            group_u1.append(u_val)
            group_id += 1
        else:
            # A only
            a_group[0,i] = group_id
            a_scale[0,i] = 1.0
            U_def = Frac(A_bounds1[i][1], M)
            u_val = max(Frac(0,1), U_def)
            group_u1.append(u_val)
            group_id += 1
# B units that are kind 2 but not matched to a kind 2 A
for j in range(256):
    if B_kinds1[j] == 2:
        i = B_to_A[j]
        if i is None or A_kinds1[i] != 2:
            b_group[0,j] = group_id
            b_scale[0,j] = 1.0
            U_def = Frac(B_bounds1[j][1], M)
            u_val = max(Frac(0,1), U_def)
            group_u1.append(u_val)
            group_id += 1

K1 = group_id
print(f"L1 groups: {K1}")

# Now for layer 2, we need to compute bounds using the g1 variables and u1. But to assign kinds, we can rely on the matching: since the networks are permutations, the kind of A unit i should be the same as its matched B unit. We can verify by computing bounds, but let's trust the permutation.
# Let's assume the matching for layer 2 can be found similarly, but we need the expressions which depend on layer 1 scales. We'll compute L2 expressions exactly using the scales we assigned.
# We'll represent L1 output expressions as: for each unit, its output = 0 if kind 0; = z (actual) if kind 1; = scale * g1[group] if kind 2.
# Then compute L2 pre-activation expressions, classify, match, assign groups, etc.

# This is essentially the same as before but using the matched pairs to force groups across networks.
# Given the time, let's try to write a compact code that does this for all layers.

# We'll build L1 output expressions as before.
exprs1 = []
for i in range(256):
    if A_kinds1[i] == 0: exprs1.append(('zero', None))
    elif A_kinds1[i] == 1:
        xc = [Frac(A_W1_i[i][j], M) for j in range(16)]
        const = Frac(A_b1_i[i], M)
        exprs1.append(('linear', (xc, const)))
    else:
        exprs1.append(('g1', (int(a_group[0,i]), Frac(a_scale[0,i]))))
for j in range(256):
    if B_kinds1[j] == 0: exprs1.append(('zero', None))
    elif B_kinds1[j] == 1:
        xc = [Frac(B_W1_i[j][k], M) for k in range(16)]
        const = Frac(B_b1_i[j], M)
        exprs1.append(('linear', (xc, const)))
    else:
        exprs1.append(('g1', (int(b_group[0,j]), Frac(b_scale[0,j]))))

# L2 expressions
def compute_L2_expr(W_row, b, exprs_in, K1):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        if expr[0] == 'zero': pass
        elif expr[0] == 'linear':
            xc, c = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
        elif expr[0] == 'g1':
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

A_exprs_L2 = [compute_L2_expr(A_W2_i[i], A_b2_i[i], exprs1[:256], K1) for i in range(256)]
B_exprs_L2 = [compute_L2_expr(B_W2_i[i], B_b2_i[i], exprs1[256:], K1) for i in range(256)]

A_L2_bounds = [bounds_L2(e, group_u1) for e in A_exprs_L2]
B_L2_bounds = [bounds_L2(e, group_u1) for e in B_exprs_L2]

A_kinds2 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in A_L2_bounds]
B_kinds2 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in B_L2_bounds]

print(f"L2 A kinds: {np.bincount(A_kinds2, minlength=3)}")
print(f"L2 B kinds: {np.bincount(B_kinds2, minlength=3)}")

# Now match L2 units. We can use the same matching logic on the expressions directly: for each A unit, find a B unit with proportional expression (including all coefficients).
# Since we have the exact expressions as Fractions, we can compute canonical forms and match.

def canonical(expr, K1):
    const, x_c, g1_c = expr
    coeffs = list(x_c) + g1_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0:
            divisor = abs(c)
            return tuple(c / divisor for c in coeffs)
    return None

A_canons = [canonical(e, K1) for e in A_exprs_L2]
B_canons = [canonical(e, K1) for e in B_exprs_L2]

# For kind 1, require exact match of the expression (since scale must be 1). For kind 2, proportional.
# Actually, for kind 1, the output is the pre-activation itself. For two kind 1 units to be equivalent, their pre-activations must be identical. For kind 2, they can be proportional.
# So we can match kind 1 by exact canonical equality, kind 2 by canonical equality (since our canonical already handles positive scaling).
matched_B2 = [False]*256
A_to_B2 = [None]*256
B_to_A2 = [None]*256

# Match kind 1
for i in range(256):
    if A_kinds2[i] == 1 and A_canons[i] is not None:
        for j in range(256):
            if B_kinds2[j] == 1 and not matched_B2[j] and A_canons[i] == B_canons[j]:
                A_to_B2[i] = j; B_to_A2[j] = i; matched_B2[j] = True; break
# Match kind 2
for i in range(256):
    if A_kinds2[i] == 2 and A_to_B2[i] is None and A_canons[i] is not None:
        for j in range(256):
            if B_kinds2[j] == 2 and not matched_B2[j] and A_canons[i] == B_canons[j]:
                A_to_B2[i] = j; B_to_A2[j] = i; matched_B2[j] = True; break
# Match kind 0
for i in range(256):
    if A_kinds2[i] == 0 and A_to_B2[i] is None:
        for j in range(256):
            if B_kinds2[j] == 0 and not matched_B2[j]:
                A_to_B2[i] = j; B_to_A2[j] = i; matched_B2[j] = True; break
# Match remaining
for i in range(256):
    if A_to_B2[i] is None:
        for j in range(256):
            if not matched_B2[j]:
                A_to_B2[i] = j; B_to_A2[j] = i; matched_B2[j] = True; break

print(f"L2 matched A: {sum(1 for x in A_to_B2 if x is not None)}")

# Now assign groups for L2.
# We'll follow similar logic: for each matched pair where both are kind 2, create group with A as def (scale 1), B scale = ratio.
# For kind 1, no group needed.
# For kind 0, no group.
# We'll compute scales and u2.

group_u2 = []
group_id2 = 0
for i in range(256):
    if A_kinds2[i] == 2:
        j = A_to_B2[i]
        if j is not None and B_kinds2[j] == 2:
            # compute ratio
            def_expr = A_exprs_L2[i]
            other_expr = B_exprs_L2[j]
            coeffs_def = list(def_expr[1]) + def_expr[2] + [def_expr[0]]
            coeffs_other = list(other_expr[1]) + other_expr[2] + [other_expr[0]]
            first_i = next(idx for idx, c in enumerate(coeffs_def) if c != 0)
            c_ratio = coeffs_other[first_i] / coeffs_def[first_i]
            a_group[1,i] = group_id2
            a_scale[1,i] = 1.0
            b_group[1,j] = group_id2
            b_scale[1,j] = float(c_ratio)  # should be exact
            U_def = A_L2_bounds[i][1]
            u_val = max(Frac(0,1), U_def / Frac(1))
            group_u2.append(u_val)
            group_id2 += 1
        else:
            a_group[1,i] = group_id2
            a_scale[1,i] = 1.0
            U_def = A_L2_bounds[i][1]
            u_val = max(Frac(0,1), U_def / Frac(1))
            group_u2.append(u_val)
            group_id2 += 1
for j in range(256):
    if B_kinds2[j] == 2:
        i = B_to_A2[j]
        if i is None or A_kinds2[i] != 2:
            b_group[1,j] = group_id2
            b_scale[1,j] = 1.0
            U_def = B_L2_bounds[j][1]
            u_val = max(Frac(0,1), U_def / Frac(1))
            group_u2.append(u_val)
            group_id2 += 1

K2 = group_id2
print(f"L2 groups: {K2}")

# Fill layer 2 kinds
for i in range(256):
    a_kind[1,i] = A_kinds2[i]
    b_kind[1,i] = B_kinds2[i]

# Layer 3 similarly...
# Given the complexity, let's stop here and see if the output expressions match with this new grouping.
# We'll build L2 output expressions and then L3, output, and check.
