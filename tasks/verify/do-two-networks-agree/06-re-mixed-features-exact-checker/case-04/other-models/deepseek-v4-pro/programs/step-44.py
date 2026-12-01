# WHY: Build certificate using matching of units across networks for each layer.
import numpy as np
from fractions import Fraction as Frac
import math

# Helper functions
def exact_float_from_frac(frac):
    f = float(frac)
    if Frac(f) == frac: return f
    num = frac.numerator
    den = frac.denominator
    twos = 0
    while num % 2 == 0:
        num //= 2; twos += 1
    log2_den = den.bit_length() - 1
    exp = twos - log2_den
    if num < 2**53:
        return float(num) * (2.0 ** exp)
    return None

# Load arrays
arrays = {k: W[k] for k in W.keys()}
M = 1
for arr in arrays.values():
    for val in arr.flatten():
        if val == 0: continue
        n, d = float(val).as_integer_ratio()
        if d > M: M = d

def to_int(v): return 0 if v == 0 else int(float(v).as_integer_ratio()[0] * (M // float(v).as_integer_ratio()[1]))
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

def classify_L(W, b):
    kinds, bounds = [], []
    for i in range(256):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L, U = bi - sum_abs, bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_k1, A_bnd1 = classify_L(A_W1, A_b1)
B_k1, B_bnd1 = classify_L(B_W1, B_b1)

def is_exact(wA,bA,wB,bB): return wA == wB and bA == bB
def is_prop(wA,bA,wB,bB):
    for j in range(16):
        if wA[j] != 0:
            n, d = wB[j], wA[j]
            if d < 0: n, d = -n, -d
            if n <= 0: return False, None
            for k in range(16):
                if wB[k]*wA[j] != wA[k]*wB[j]: return False, None
            if bB*wA[j] != bA*wB[j]: return False, None
            return True, (n, d)
    return False, None

# Match layer 1
matched_B = [False]*256
A_to_B, B_to_A = [None]*256, [None]*256
for i in range(256):
    if A_k1[i] == 1:
        for j in range(256):
            if B_k1[j] == 1 and not matched_B[j] and is_exact(A_W1[i], A_b1[i], B_W1[j], B_b1[j]):
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_k1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 2 and not matched_B[j]:
                ok, _ = is_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
                if ok: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_k1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 0 and not matched_B[j]:
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_to_B[i] is None:
        for j in range(256):
            if not matched_B[j]: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break

# Arrays for certificate
a_kind = np.zeros((3,256)); a_group = np.zeros((3,256)); a_scale = np.ones((3,256))
b_kind = np.zeros((3,256)); b_group = np.zeros((3,256)); b_scale = np.ones((3,256))
for i in range(256): a_kind[0,i]=A_k1[i]; b_kind[0,i]=B_k1[i]

# Layer 1 groups
gid = 0; group_u1 = []
for i in range(256):
    if A_k1[i] == 2:
        j = A_to_B[i]
        if j is not None and B_k1[j] == 2:
            ok, (n,d) = is_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
            c = Frac(n,d)
            a_group[0,i]=gid; a_scale[0,i]=1.0
            b_group[0,j]=gid; b_scale[0,j]=exact_float_from_frac(c)
            U_def = Frac(A_bnd1[i][1], M)
            group_u1.append(max(Frac(0,1), U_def))
            gid += 1
        else:
            a_group[0,i]=gid; a_scale[0,i]=1.0
            group_u1.append(max(Frac(0,1), Frac(A_bnd1[i][1], M)))
            gid += 1
for j in range(256):
    if B_k1[j] == 2 and (B_to_A[j] is None or A_k1[B_to_A[j]] != 2):
        b_group[0,j]=gid; b_scale[0,j]=1.0
        group_u1.append(max(Frac(0,1), Frac(B_bnd1[j][1], M)))
        gid += 1
K1 = gid

# Build L1 output expressions
def make_expr1(kind, W, b, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', ([Frac(W[k],M) for k in range(16)], Frac(b,M)))
    return ('g1', (int(group), Frac(scale)))

exprs1 = [make_expr1(A_k1[i], A_W1[i], A_b1[i], a_group[0,i], a_scale[0,i]) for i in range(256)] + \
         [make_expr1(B_k1[j], B_W1[j], B_b1[j], b_group[0,j], b_scale[0,j]) for j in range(256)]

# Layer 2 helper
def compute_L2(W_row, b, exprs_in, K1):
    const, xc, gc = Frac(b,M), [Frac(0,1)]*16, [Frac(0,1)]*K1
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            c, x = ex[1]; const += w * c
            for i in range(16): xc[i] += w * x[i]
        elif ex[0] == 'g1':
            g_idx, s = ex[1]; gc[g_idx] += w * s
    return (const, xc, gc)

def bounds_L2(e, u1):
    const, xc, gc = e
    L = U = const
    for c in xc: a = abs(c); L -= a; U += a
    for k, c in enumerate(gc):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

A_ex2 = [compute_L2(A_W2[i], A_b2[i], exprs1[:256], K1) for i in range(256)]
B_ex2 = [compute_L2(B_W2[i], B_b2[i], exprs1[256:], K1) for i in range(256)]
A_bnd2 = [bounds_L2(e, group_u1) for e in A_ex2]
B_bnd2 = [bounds_L2(e, group_u1) for e in B_ex2]
A_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd2]
B_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd2]
for i in range(256): a_kind[1,i]=A_k2[i]; b_kind[1,i]=B_k2[i]

def canon_L2(e, K1):
    const, xc, gc = e
    coeffs = list(xc) + gc + [const]
    for i, c in enumerate(coeffs):
        if c != 0: return tuple(c / abs(c) for c in coeffs)
    return None

A_can2 = [canon_L2(e, K1) for e in A_ex2]
B_can2 = [canon_L2(e, K1) for e in B_ex2]

# Match L2
matched_B2 = [False]*256
A2B, B2A = [None]*256, [None]*256
for i in range(256):
    if A_k2[i] == 1 and A_can2[i] is not None:
        for j in range(256):
            if B_k2[j] == 1 and not matched_B2[j] and A_can2[i] == B_can2[j]:
                A2B[i]=j; B2A[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A_k2[i] == 2 and A2B[i] is None and A_can2[i] is not None:
        for j in range(256):
            if B_k2[j] == 2 and not matched_B2[j] and A_can2[i] == B_can2[j]:
                A2B[i]=j; B2A[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A_k2[i] == 0 and A2B[i] is None:
        for j in range(256):
            if B_k2[j] == 0 and not matched_B2[j]:
                A2B[i]=j; B2A[j]=i; matched_B2[j]=True; break
for i in range(256):
    if A2B[i] is None:
        for j in range(256):
            if not matched_B2[j]: A2B[i]=j; B2A[j]=i; matched_B2[j]=True; break

# L2 groups
gid2 = 0; group_u2 = []
for i in range(256):
    if A_k2[i] == 2:
        j = A2B[i]
        if j is not None and B_k2[j] == 2:
            def_e, oth_e = A_ex2[i], B_ex2[j]
            coeffs_d = list(def_e[1]) + def_e[2] + [def_e[0]]
            coeffs_o = list(oth_e[1]) + oth_e[2] + [oth_e[0]]
            fi = next(idx for idx,c in enumerate(coeffs_d) if c!=0)
            c_rat = coeffs_o[fi] / coeffs_d[fi]
            a_group[1,i]=gid2; a_scale[1,i]=1.0
            b_group[1,j]=gid2; b_scale[1,j]=exact_float_from_frac(c_rat)
            group_u2.append(max(Frac(0,1), A_bnd2[i][1]))
            gid2 += 1
        else:
            a_group[1,i]=gid2; a_scale[1,i]=1.0
            group_u2.append(max(Frac(0,1), A_bnd2[i][1]))
            gid2 += 1
for j in range(256):
    if B_k2[j] == 2 and (B2A[j] is None or A_k2[B2A[j]] != 2):
        b_group[1,j]=gid2; b_scale[1,j]=1.0
        group_u2.append(max(Frac(0,1), B_bnd2[j][1]))
        gid2 += 1
K2 = gid2

# L2 output expressions
def make_expr2(kind, e, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', e)
    return ('g2', (int(group), Frac(scale)))

exprs2 = [make_expr2(A_k2[i], A_ex2[i], a_group[1,i], a_scale[1,i]) for i in range(256)] + \
         [make_expr2(B_k2[j], B_ex2[j], b_group[1,j], b_scale[1,j]) for j in range(256)]

# Layer 3
def compute_L3(W_row, b, exprs_in, K1, K2):
    const, xc, g1c, g2c = Frac(b,M), [Frac(0,1)]*16, [Frac(0,1)]*K1, [Frac(0,1)]*K2
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            c, x, gc1 = ex[1]; const += w * c
            for i in range(16): xc[i] += w * x[i]
            for k in range(K1): g1c[k] += w * gc1[k]
        elif ex[0] == 'g2':
            g_idx, s = ex[1]; g2c[g_idx] += w * s
    return (const, xc, g1c, g2c)

def bounds_L3(e, u1, u2):
    const, xc, g1c, g2c = e
    L = U = const
    for c in xc: a = abs(c); L -= a; U += a
    for k,c in enumerate(g1c):
        if c>0: U += c*u1[k]
        elif c<0: L += c*u1[k]
    for k,c in enumerate(g2c):
        if c>0: U += c*u2[k]
        elif c<0: L += c*u2[k]
    return L, U

A_ex3 = [compute_L3(A_W3[i], A_b3[i], exprs2[:256], K1, K2) for i in range(256)]
B_ex3 = [compute_L3(B_W3[i], B_b3[i], exprs2[256:], K1, K2) for i in range(256)]
A_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in A_ex3]
B_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in B_ex3]
A_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd3]
B_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd3]
for i in range(256): a_kind[2,i]=A_k3[i]; b_kind[2,i]=B_k3[i]

def canon_L3(e, K1, K2):
    const, xc, g1c, g2c = e
    coeffs = list(xc) + g1c + g2c + [const]
    for i,c in enumerate(coeffs):
        if c!=0: return tuple(c/abs(c) for c in coeffs)
    return None

A_can3 = [canon_L3(e, K1, K2) for e in A_ex3]
B_can3 = [canon_L3(e, K1, K2) for e in B_ex3]

# Match L3
matched_B3 = [False]*256
A3B, B3A = [None]*256, [None]*256
for i in range(256):
    if A_k3[i] == 1 and A_can3[i] is not None:
        for j in range(256):
            if B_k3[j] == 1 and not matched_B3[j] and A_can3[i] == B_can3[j]:
                A3B[i]=j; B3A[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A_k3[i] == 2 and A3B[i] is None and A_can3[i] is not None:
        for j in range(256):
            if B_k3[j] == 2 and not matched_B3[j] and A_can3[i] == B_can3[j]:
                A3B[i]=j; B3A[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A_k3[i] == 0 and A3B[i] is None:
        for j in range(256):
            if B_k3[j] == 0 and not matched_B3[j]:
                A3B[i]=j; B3A[j]=i; matched_B3[j]=True; break
for i in range(256):
    if A3B[i] is None:
        for j in range(256):
            if not matched_B3[j]: A3B[i]=j; B3A[j]=i; matched_B3[j]=True; break

# L3 groups
gid3 = 0; group_u3 = []
for i in range(256):
    if A_k3[i] == 2:
        j = A3B[i]
        if j is not None and B_k3[j] == 2:
            def_e, oth_e = A_ex3[i], B_ex3[j]
            coeffs_d = list(def_e[1]) + def_e[2] + def_e[3] + [def_e[0]]
            coeffs_o = list(oth_e[1]) + oth_e[2] + oth_e[3] + [oth_e[0]]
            fi = next(idx for idx,c in enumerate(coeffs_d) if c!=0)
            c_rat = coeffs_o[fi] / coeffs_d[fi]
            a_group[2,i]=gid3; a_scale[2,i]=1.0
            b_group[2,j]=gid3; b_scale[2,j]=exact_float_from_frac(c_rat)
            group_u3.append(max(Frac(0,1), A_bnd3[i][1]))
            gid3 += 1
        else:
            a_group[2,i]=gid3; a_scale[2,i]=1.0
            group_u3.append(max(Frac(0,1), A_bnd3[i][1]))
            gid3 += 1
for j in range(256):
    if B_k3[j] == 2 and (B3A[j] is None or A_k3[B3A[j]] != 2):
        b_group[2,j]=gid3; b_scale[2,j]=1.0
        group_u3.append(max(Frac(0,1), B_bnd3[j][1]))
        gid3 += 1
K3 = gid3

# L3 output expressions
def make_expr3(kind, e, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', e)
    return ('g3', (int(group), Frac(scale)))

exprs3 = [make_expr3(A_k3[i], A_ex3[i], a_group[2,i], a_scale[2,i]) for i in range(256)] + \
         [make_expr3(B_k3[j], B_ex3[j], b_group[2,j], b_scale[2,j]) for j in range(256)]

# Output layer
def compute_out(W_row, b, exprs_in, K1, K2, K3):
    const, xc, g1c, g2c, g3c = Frac(b,M), [Frac(0,1)]*16, [Frac(0,1)]*K1, [Frac(0,1)]*K2, [Frac(0,1)]*K3
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin':
            c, x, gc1, gc2 = ex[1]; const += w * c
            for i in range(16): xc[i] += w * x[i]
            for k in range(K1): g1c[k] += w * gc1[k]
            for k in range(K2): g2c[k] += w * gc2[k]
        elif ex[0] == 'g3':
            g_idx, s = ex[1]; g3c[g_idx] += w * s
    return (const, xc, g1c, g2c, g3c)

yA = compute_out(A_W4[0], A_b4[0], exprs3[:256], K1, K2, K3)
yB = compute_out(B_W4[0], B_b4[0], exprs3[256:], K1, K2, K3)

# Check equality
all_eq = True
cA,xA,g1A,g2A,g3A = yA
cB,xB,g1B,g2B,g3B = yB
if cA != cB: all_eq=False; print("const diff:", cA-cB)
for i in range(16):
    if xA[i] != xB[i]: all_eq=False; print(f"x[{i}] diff:", xA[i]-xB[i])
for k in range(K1):
    if g1A[k] != g1B[k]: all_eq=False; print(f"g1[{k}] diff:", g1A[k]-g1B[k])
for k in range(K2):
    if g2A[k] != g2B[k]: all_eq=False; print(f"g2[{k}] diff:", g2A[k]-g2B[k])
for k in range(K3):
    if g3A[k] != g3B[k]: all_eq=False; print(f"g3[{k}] diff:", g3A[k]-g3B[k])

if all_eq:
    print("Outputs identical!")
else:
    print("Outputs differ!")

# Save answer
verdict = np.array([1.0] if all_eq else [0.0])
x = np.zeros(16)
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
print(f"K1={K1}, K2={K2}, K3={K3}")
