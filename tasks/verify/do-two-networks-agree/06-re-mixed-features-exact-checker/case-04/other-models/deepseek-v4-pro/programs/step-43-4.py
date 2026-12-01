# WHY: Continue the certificate construction with the new matching-based groups for layers 1 and 2, then layer 3 and output.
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

# We'll re-run the matching and grouping for L1 and L2 in a compact way, then L3, then output.
# We'll store all the necessary arrays.

# L1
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

def is_exact(wA, bA, wB, bB): return wA == wB and bA == bB
def is_pos_prop(wA, bA, wB, bB):
    for j in range(16):
        if wA[j] != 0:
            c_num = wB[j]; c_den = wA[j]
            if c_den < 0: c_num = -c_num; c_den = -c_den
            if c_num <= 0: return False, None
            for k in range(16):
                if wB[k] * wA[j] != wA[k] * wB[j]: return False, None
            if bB * wA[j] != bA * wB[j]: return False, None
            return True, (c_num, c_den)
    return False, None

# Match L1
matched_B = [False]*256
A_to_B = [None]*256; B_to_A = [None]*256
for i in range(256):
    if A_kinds1[i] == 1:
        for j in range(256):
            if B_kinds1[j] == 1 and not matched_B[j] and is_exact(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j]):
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_kinds1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 2 and not matched_B[j]:
                ok, ratio = is_pos_prop(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j])
                if ok: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_kinds1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 0 and not matched_B[j]:
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_to_B[i] is None:
        for j in range(256):
            if not matched_B[j]: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break

a_kind = np.zeros((3,256)); a_group = np.zeros((3,256)); a_scale = np.ones((3,256))
b_kind = np.zeros((3,256)); b_group = np.zeros((3,256)); b_scale = np.ones((3,256))
for i in range(256): a_kind[0,i] = A_kinds1[i]; b_kind[0,i] = B_kinds1[i]

# L1 groups
group_id = 0
group_u1 = []
for i in range(256):
    if A_kinds1[i] == 2:
        j = A_to_B[i]
        if j is not None and B_kinds1[j] == 2:
            ok, (num, den) = is_pos_prop(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j])
            c = Frac(num, den) if ok else Frac(1,1)
            a_group[0,i] = group_id; a_scale[0,i] = 1.0
            b_group[0,j] = group_id; b_scale[0,j] = float(c)
            U_def = Frac(A_bounds1[i][1], M)
            group_u1.append(max(Frac(0,1), U_def))
            group_id += 1
        else:
            a_group[0,i] = group_id; a_scale[0,i] = 1.0
            group_u1.append(max(Frac(0,1), Frac(A_bounds1[i][1], M)))
            group_id += 1
for j in range(256):
    if B_kinds1[j] == 2:
        i = B_to_A[j]
        if i is None or A_kinds1[i] != 2:
            b_group[0,j] = group_id; b_scale[0,j] = 1.0
            group_u1.append(max(Frac(0,1), Frac(B_bounds1[j][1], M)))
            group_id += 1
K1 = group_id

# L1 output expressions
exprs1 = []
for i in range(256):
    if A_kinds1[i] == 0: exprs1.append(('zero', None))
    elif A_kinds1[i] == 1: exprs1.append(('linear', ([Frac(A_W1_i[i][k], M) for k in range(16)], Frac(A_b1_i[i], M))))
    else: exprs1.append(('g1', (int(a_group[0,i]), Frac(a_scale[0,i]))))
for j in range(256):
    if B_kinds1[j] == 0: exprs1.append(('zero', None))
    elif B_kinds1[j] == 1: exprs1.append(('linear', ([Frac(B_W1_i[j][k], M) for k in range(16)], Frac(B_b1_i[j], M))))
    else: exprs1.append(('g1', (int(b_group[0,j]), Frac(b_scale[0,j]))))

# L2
def compute_L2(W_row, b, exprs_in, K1):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        if expr[0] == 'zero': pass
        elif expr[0] == 'linear':
            xc, c = expr[1]; const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
        elif expr[0] == 'g1':
            g_idx, scale = expr[1]; g1_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c)

def bounds_L2(expr, u1):
    const, x_c, g1_c = expr
    L = const; U = const
    for c in x_c: abs_c = abs(c); L -= abs_c; U += abs_c
    for k, c in enumerate(g1_c):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

A_exprs_L2 = [compute_L2(A_W2_i[i], A_b2_i[i], exprs1[:256], K1) for i in range(256)]
B_exprs_L2 = [compute_L2(B_W2_i[i], B_b2_i[i], exprs1[256:], K1) for i in range(256)]
A_L2_bounds = [bounds_L2(e, group_u1) for e in A_exprs_L2]
B_L2_bounds = [bounds_L2(e, group_u1) for e in B_exprs_L2]
A_kinds2 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in A_L2_bounds]
B_kinds2 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in B_L2_bounds]
for i in range(256): a_kind[1,i] = A_kinds2[i]; b_kind[1,i] = B_kinds2[i]

def canonical(expr, K1):
    const, x_c, g1_c = expr
    coeffs = list(x_c) + g1_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0: divisor = abs(c); return tuple(c / divisor for c in coeffs)
    return None

A_canons = [canonical(e, K1) for e in A_exprs_L2]
B_canons = [canonical(e, K1) for e in B_exprs_L2]

# Match L2
matched_B2 = [False]*256
A_to_B2 = [None]*256; B_to_A2 = [None]*256
for i in range(256):
    if A_kinds2[i] == 1 and A_canons[i] is not None:
        for j in range(256):
            if B_kinds2[j] == 1 and not matched_B2[j] and A_canons[i] == B_canons[j]:
                A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A_kinds2[i] == 2 and A_to_B2[i] is None and A_canons[i] is not None:
        for j in range(256):
            if B_kinds2[j] == 2 and not matched_B2[j] and A_canons[i] == B_canons[j]:
                A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A_kinds2[i] == 0 and A_to_B2[i] is None:
        for j in range(256):
            if B_kinds2[j] == 0 and not matched_B2[j]:
                A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A_to_B2[i] is None:
        for j in range(256):
            if not matched_B2[j]: A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break

# L2 groups
group_u2 = []
group_id2 = 0
for i in range(256):
    if A_kinds2[i] == 2:
        j = A_to_B2[i]
        if j is not None and B_kinds2[j] == 2:
            def_expr = A_exprs_L2[i]; other_expr = B_exprs_L2[j]
            coeffs_def = list(def_expr[1]) + def_expr[2] + [def_expr[0]]
            coeffs_other = list(other_expr[1]) + other_expr[2] + [other_expr[0]]
            first_i = next(idx for idx, c in enumerate(coeffs_def) if c != 0)
            c_ratio = coeffs_other[first_i] / coeffs_def[first_i]
            a_group[1,i] = group_id2; a_scale[1,i] = 1.0
            b_group[1,j] = group_id2; b_scale[1,j] = float(c_ratio)
            U_def = A_L2_bounds[i][1]
            group_u2.append(max(Frac(0,1), U_def / Frac(1)))
            group_id2 += 1
        else:
            a_group[1,i] = group_id2; a_scale[1,i] = 1.0
            group_u2.append(max(Frac(0,1), A_L2_bounds[i][1] / Frac(1)))
            group_id2 += 1
for j in range(256):
    if B_kinds2[j] == 2:
        i = B_to_A2[j]
        if i is None or A_kinds2[i] != 2:
            b_group[1,j] = group_id2; b_scale[1,j] = 1.0
            group_u2.append(max(Frac(0,1), B_L2_bounds[j][1] / Frac(1)))
            group_id2 += 1
K2 = group_id2

# L2 output expressions
exprs2 = []
for i in range(256):
    if A_kinds2[i] == 0: exprs2.append(('zero', None))
    elif A_kinds2[i] == 1: exprs2.append(('linear', A_exprs_L2[i]))
    else: exprs2.append(('g2', (int(a_group[1,i]), Frac(a_scale[1,i]))))
for j in range(256):
    if B_kinds2[j] == 0: exprs2.append(('zero', None))
    elif B_kinds2[j] == 1: exprs2.append(('linear', B_exprs_L2[j]))
    else: exprs2.append(('g2', (int(b_group[1,j]), Frac(b_scale[1,j]))))

# L3
def compute_L3(W_row, b, exprs_in, K1, K2):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        if expr[0] == 'zero': pass
        elif expr[0] == 'linear':
            c, xc, gc1 = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
            for k in range(K1): g1_c[k] += w_frac * gc1[k]
        elif expr[0] == 'g2':
            g_idx, scale = expr[1]; g2_c[g_idx] += w_frac * scale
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

A_exprs_L3 = [compute_L3(A_W3_i[i], A_b3_i[i], exprs2[:256], K1, K2) for i in range(256)]
B_exprs_L3 = [compute_L3(B_W3_i[i], B_b3_i[i], exprs2[256:], K1, K2) for i in range(256)]
A_L3_bounds = [bounds_L3(e, group_u1, group_u2) for e in A_exprs_L3]
B_L3_bounds = [bounds_L3(e, group_u1, group_u2) for e in B_exprs_L3]
A_kinds3 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in A_L3_bounds]
B_kinds3 = [0 if U <= 0 else (1 if L >= 0 else 2) for (L,U) in B_L3_bounds]
for i in range(256): a_kind[2,i] = A_kinds3[i]; b_kind[2,i] = B_kinds3[i]

def canonical_L3(expr, K1, K2):
    const, x_c, g1_c, g2_c = expr
    coeffs = list(x_c) + g1_c + g2_c + [const]
    for i, c in enumerate(coeffs):
        if c != 0: divisor = abs(c); return tuple(c / divisor for c in coeffs)
    return None

A_canons3 = [canonical_L3(e, K1, K2) for e in A_exprs_L3]
B_canons3 = [canonical_L3(e, K1, K2) for e in B_exprs_L3]

# Match L3
matched_B3 = [False]*256
A_to_B3 = [None]*256; B_to_A3 = [None]*256
for i in range(256):
    if A_kinds3[i] == 1 and A_canons3[i] is not None:
        for j in range(256):
            if B_kinds3[j] == 1 and not matched_B3[j] and A_canons3[i] == B_canons3[j]:
                A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A_kinds3[i] == 2 and A_to_B3[i] is None and A_canons3[i] is not None:
        for j in range(256):
            if B_kinds3[j] == 2 and not matched_B3[j] and A_canons3[i] == B_canons3[j]:
                A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A_kinds3[i] == 0 and A_to_B3[i] is None:
        for j in range(256):
            if B_kinds3[j] == 0 and not matched_B3[j]:
                A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A_to_B3[i] is None:
        for j in range(256):
            if not matched_B3[j]: A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break

# L3 groups
group_u3 = []
group_id3 = 0
for i in range(256):
    if A_kinds3[i] == 2:
        j = A_to_B3[i]
        if j is not None and B_kinds3[j] == 2:
            def_expr = A_exprs_L3[i]; other_expr = B_exprs_L3[j]
            coeffs_def = list(def_expr[1]) + def_expr[2] + def_expr[3] + [def_expr[0]]
            coeffs_other = list(other_expr[1]) + other_expr[2] + other_expr[3] + [other_expr[0]]
            first_i = next(idx for idx, c in enumerate(coeffs_def) if c != 0)
            c_ratio = coeffs_other[first_i] / coeffs_def[first_i]
            a_group[2,i] = group_id3; a_scale[2,i] = 1.0
            b_group[2,j] = group_id3; b_scale[2,j] = float(c_ratio)
            U_def = A_L3_bounds[i][1]
            group_u3.append(max(Frac(0,1), U_def / Frac(1)))
            group_id3 += 1
        else:
            a_group[2,i] = group_id3; a_scale[2,i] = 1.0
            group_u3.append(max(Frac(0,1), A_L3_bounds[i][1] / Frac(1)))
            group_id3 += 1
for j in range(256):
    if B_kinds3[j] == 2:
        i = B_to_A3[j]
        if i is None or A_kinds3[i] != 2:
            b_group[2,j] = group_id3; b_scale[2,j] = 1.0
            group_u3.append(max(Frac(0,1), B_L3_bounds[j][1] / Frac(1)))
            group_id3 += 1
K3 = group_id3

# L3 output expressions
exprs3 = []
for i in range(256):
    if A_kinds3[i] == 0: exprs3.append(('zero', None))
    elif A_kinds3[i] == 1: exprs3.append(('linear', A_exprs_L3[i]))
    else: exprs3.append(('g3', (int(a_group[2,i]), Frac(a_scale[2,i]))))
for j in range(256):
    if B_kinds3[j] == 0: exprs3.append(('zero', None))
    elif B_kinds3[j] == 1: exprs3.append(('linear', B_exprs_L3[j]))
    else: exprs3.append(('g3', (int(b_group[2,j]), Frac(b_scale[2,j]))))

# Output
def compute_out(W_row, b, exprs_in, K1, K2, K3):
    const = Frac(b, M)
    x_c = [Frac(0,1)]*16
    g1_c = [Frac(0,1)]*K1
    g2_c = [Frac(0,1)]*K2
    g3_c = [Frac(0,1)]*K3
    for j, expr in enumerate(exprs_in):
        w_int = W_row[j]
        if w_int == 0: continue
        w_frac = Frac(w_int, M)
        if expr[0] == 'zero': pass
        elif expr[0] == 'linear':
            c, xc, gc1, gc2 = expr[1]
            const += w_frac * c
            for i in range(16): x_c[i] += w_frac * xc[i]
            for k in range(K1): g1_c[k] += w_frac * gc1[k]
            for k in range(K2): g2_c[k] += w_frac * gc2[k]
        elif expr[0] == 'g3':
            g_idx, scale = expr[1]; g3_c[g_idx] += w_frac * scale
    return (const, x_c, g1_c, g2_c, g3_c)

y_A = compute_out(A_W4_i[0], A_b4_i[0], exprs3[:256], K1, K2, K3)
y_B = compute_out(B_W4_i[0], B_b4_i[0], exprs3[256:], K1, K2, K3)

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

# Save answer
verdict = np.array([1.0] if all_zero else [0.0])
x = np.zeros(16)
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
print("K1, K2, K3:", K1, K2, K3)
