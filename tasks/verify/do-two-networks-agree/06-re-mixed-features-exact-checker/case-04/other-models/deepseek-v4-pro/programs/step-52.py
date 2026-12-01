# WHY: Build the certificate using permutation matching with correct indentation and variable names.
import numpy as np
from fractions import Fraction as Frac
import math, time

t0 = time.time()

def exact_float(frac):
    f = float(frac)
    if Frac(f) == frac:
        return f
    num, den = frac.numerator, frac.denominator
    twos = 0
    while num % 2 == 0:
        num //= 2
        twos += 1
    log2_den = den.bit_length() - 1
    exp = twos - log2_den
    if num < 2**53:
        return float(num) * (2.0 ** exp)
    return f

# Load arrays
arrays = {k: W[k] for k in W.keys()}
M = 1
for arr in arrays.values():
    for v in arr.flatten():
        if v == 0:
            continue
        n, d = float(v).as_integer_ratio()
        if d > M:
            M = d

def to_int(v):
    if v == 0:
        return 0
    n, d = float(v).as_integer_ratio()
    return n * (M // d)

def mat_int(mat):
    return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]

def vec_int(vec):
    return [to_int(vec[i]) for i in range(vec.shape[0])]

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
    for i in range(len(W)):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L, U = bi - sum_abs, bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_k1, A_bnd1 = classify_L(A_W1, A_b1)
B_k1, B_bnd1 = classify_L(B_W1, B_b1)

def is_exact(wA, bA, wB, bB):
    return wA == wB and bA == bB

def is_pos_prop(wA, bA, wB, bB):
    for j in range(16):
        if wA[j] != 0:
            n, d = wB[j], wA[j]
            if d < 0:
                n, d = -n, -d
            if n <= 0:
                return False, None
            for k in range(16):
                if wB[k] * wA[j] != wA[k] * wB[j]:
                    return False, None
            if bB * wA[j] != bA * wB[j]:
                return False, None
            return True, (n, d)
    return False, None

# L1 matching
mb1 = [False]*256
A2B1 = [None]*256
B2A1 = [None]*256
sB1 = [Frac(1,1)]*256

for i in range(256):
    if A_k1[i] == 1:
        for j in range(256):
            if B_k1[j] == 1 and not mb1[j] and is_exact(A_W1[i], A_b1[i], B_W1[j], B_b1[j]):
                A2B1[i] = j; B2A1[j] = i; mb1[j] = True; break
for i in range(256):
    if A_k1[i] == 2 and A2B1[i] is None:
        for j in range(256):
            if B_k1[j] == 2 and not mb1[j]:
                ok, ratio = is_pos_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
                if ok:
                    n, d = ratio
                    A2B1[i] = j; B2A1[j] = i; mb1[j] = True; sB1[j] = Frac(n, d); break
for i in range(256):
    if A_k1[i] == 0 and A2B1[i] is None:
        for j in range(256):
            if B_k1[j] == 0 and not mb1[j]:
                A2B1[i] = j; B2A1[j] = i; mb1[j] = True; break
for i in range(256):
    if A2B1[i] is None:
        for j in range(256):
            if not mb1[j]:
                A2B1[i] = j; B2A1[j] = i; mb1[j] = True; break

# L2 matching
def find_L2(i):
    for j in range(256):
        r = None; ok = True
        for k in range(256):
            av = A_W2[i][k]
            if av == 0: continue
            t = A2B1[k]
            if t is None: ok = False; break
            bv = B_W2[j][t]; s = sB1[t]
            lhs = Frac(bv, 1) * s
            rhs = Frac(av, 1)
            if r is None:
                if av == 0: ok = False; break
                r = lhs / rhs
                if r <= 0: ok = False; break
            elif lhs / rhs != r: ok = False; break
        if not ok: continue
        if Frac(B_b2[j], 1) != r * Frac(A_b2[i], 1): continue
        return j, r
    return None

mb2 = [False]*256
A2B2 = [None]*256; B2A2 = [None]*256; sB2 = [Frac(1,1)]*256
for i in range(256):
    res = find_L2(i)
    if res:
        j, r = res
        A2B2[i] = j; B2A2[j] = i; mb2[j] = True; sB2[j] = r
for i in range(256):
    if A2B2[i] is None:
        for j in range(256):
            if not mb2[j]:
                A2B2[i] = j; B2A2[j] = i; mb2[j] = True; break

# L3 matching
def find_L3(i):
    for j in range(256):
        r = None; ok = True
        for k in range(256):
            av = A_W3[i][k]
            if av == 0: continue
            t = A2B2[k]
            if t is None: ok = False; break
            bv = B_W3[j][t]; s = sB2[t]
            lhs = Frac(bv, 1) * s
            rhs = Frac(av, 1)
            if r is None:
                if av == 0: ok = False; break
                r = lhs / rhs
                if r <= 0: ok = False; break
            elif lhs / rhs != r: ok = False; break
        if not ok: continue
        if Frac(B_b3[j], 1) != r * Frac(A_b3[i], 1): continue
        return j, r
    return None

mb3 = [False]*256
A2B3 = [None]*256; B2A3 = [None]*256; sB3 = [Frac(1,1)]*256
for i in range(256):
    res = find_L3(i)
    if res:
        j, r = res
        A2B3[i] = j; B2A3[j] = i; mb3[j] = True; sB3[j] = r
for i in range(256):
    if A2B3[i] is None:
        for j in range(256):
            if not mb3[j]:
                A2B3[i] = j; B2A3[j] = i; mb3[j] = True; break

# Output match check
r_out = None
ok_out = True
for k in range(256):
    av = A_W4[0][k]
    if av == 0: continue
    t = A2B3[k]
    if t is None: ok_out = False; break
    bv = B_W4[0][t]; s = sB3[t]
    lhs = Frac(bv, 1) * s
    rhs = Frac(av, 1)
    if r_out is None:
        r_out = lhs / rhs
    elif lhs / rhs != r_out:
        ok_out = False; break
if ok_out and Frac(B_b4[0], 1) == r_out * Frac(A_b4[0], 1):
    print(f"Output matched, r_out = {r_out}")
else:
    print(f"Output mismatch! r_out = {r_out}")

# Build certificate
a_kind = np.zeros((3,256)); a_group = np.zeros((3,256)); a_scale = np.ones((3,256))
b_kind = np.zeros((3,256)); b_group = np.zeros((3,256)); b_scale = np.ones((3,256))

gid = 0
gu1 = []

# L1 groups
for i in range(256):
    a_kind[0,i] = A_k1[i]
    if A_k1[i] == 2:
        a_group[0,i] = gid; a_scale[0,i] = 1.0
        j = A2B1[i]
        if j is not None and B_k1[j] == 2:
            b_group[0,j] = gid; b_scale[0,j] = exact_float(sB1[j])
        U = Frac(A_bnd1[i][1], M)
        gu1.append(max(Frac(0,1), U))
        gid += 1
for j in range(256):
    b_kind[0,j] = B_k1[j]
    if B_k1[j] == 2 and b_group[0,j] == 0:
        b_group[0,j] = gid; b_scale[0,j] = 1.0
        U = Frac(B_bnd1[j][1], M)
        gu1.append(max(Frac(0,1), U))
        gid += 1
K1 = gid

# L1 expressions
def mk1(kind, W, b, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', ([Frac(W[k], M) for k in range(16)], Frac(b, M)))
    return ('g1', (int(group), Frac(scale)))

exprs1 = [mk1(A_k1[i], A_W1[i], A_b1[i], a_group[0,i], a_scale[0,i]) for i in range(256)] + \
         [mk1(B_k1[j], B_W1[j], B_b1[j], b_group[0,j], b_scale[0,j]) for j in range(256)]

# L2
def compL2(Wr, b, ex, K):
    c = Frac(b, M)
    x = [Frac(0,1)]*16
    g = [Frac(0,1)]*K
    for jj, e in enumerate(ex):
        w = Frac(Wr[jj], M)
        if w == 0: continue
        if e[0] == 'zero': pass
        elif e[0] == 'lin':
            cc, xx = e[1]
            c += w * cc
            for ii in range(16):
                x[ii] += w * xx[ii]
        elif e[0] == 'g1':
            gi, ss = e[1]
            g[gi] += w * ss
    return (c, x, g)

def bndL2(e, u):
    c, x, g = e
    L = U = c
    for cc in x:
        a = abs(cc); L -= a; U += a
    for kk, cc in enumerate(g):
        if cc > 0: U += cc * u[kk]
        elif cc < 0: L += cc * u[kk]
    return L, U

Ae2 = [compL2(A_W2[i], A_b2[i], exprs1[:256], K1) for i in range(256)]
Be2 = [compL2(B_W2[j], B_b2[j], exprs1[256:], K1) for j in range(256)]
Ab2 = [bndL2(e, gu1) for e in Ae2]
Bb2 = [bndL2(e, gu1) for e in Be2]
Ak2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in Ab2]
Bk2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in Bb2]
for i in range(256): a_kind[1,i] = Ak2[i]; b_kind[1,i] = Bk2[i]

gu2 = []
for i in range(256):
    if Ak2[i] == 2:
        a_group[1,i] = gid; a_scale[1,i] = 1.0
        j = A2B2[i]
        if j is not None and Bk2[j] == 2:
            b_group[1,j] = gid; b_scale[1,j] = exact_float(sB2[j])
        gu2.append(max(Frac(0,1), Ab2[i][1]))
        gid += 1
for j in range(256):
    if Bk2[j] == 2 and b_group[1,j] == 0:
        b_group[1,j] = gid; b_scale[1,j] = 1.0
        gu2.append(max(Frac(0,1), Bb2[j][1]))
        gid += 1
K2 = gid - K1

def mk2(kind, e, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', e)
    return ('g2', (int(group), Frac(scale)))

exprs2 = [mk2(Ak2[i], Ae2[i], a_group[1,i], a_scale[1,i]) for i in range(256)] + \
         [mk2(Bk2[j], Be2[j], b_group[1,j], b_scale[1,j]) for j in range(256)]

# L3
def compL3(Wr, b, ex, K1, K2):
    c = Frac(b, M)
    x = [Frac(0,1)]*16
    g1 = [Frac(0,1)]*K1
    g2 = [Frac(0,1)]*K2
    for jj, e in enumerate(ex):
        w = Frac(Wr[jj], M)
        if w == 0: continue
        if e[0] == 'zero': pass
        elif e[0] == 'lin':
            cc, xx, gc1 = e[1]
            c += w * cc
            for ii in range(16): x[ii] += w * xx[ii]
            for kk in range(K1): g1[kk] += w * gc1[kk]
        elif e[0] == 'g2':
            gi, ss = e[1]
            g2[gi] += w * ss
    return (c, x, g1, g2)

def bndL3(e, u1, u2):
    c, x, g1, g2 = e
    L = U = c
    for cc in x:
        a = abs(cc); L -= a; U += a
    for kk, cc in enumerate(g1):
        if cc > 0: U += cc * u1[kk]
        elif cc < 0: L += cc * u1[kk]
    for kk, cc in enumerate(g2):
        if cc > 0: U += cc * u2[kk]
        elif cc < 0: L += cc * u2[kk]
    return L, U

Ae3 = [compL3(A_W3[i], A_b3[i], exprs2[:256], K1, K2) for i in range(256)]
Be3 = [compL3(B_W3[j], B_b3[j], exprs2[256:], K1, K2) for j in range(256)]
Ab3 = [bndL3(e, gu1, gu2) for e in Ae3]
Bb3 = [bndL3(e, gu1, gu2) for e in Be3]
Ak3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in Ab3]
Bk3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in Bb3]
for i in range(256): a_kind[2,i] = Ak3[i]; b_kind[2,i] = Bk3[i]

gu3 = []
for i in range(256):
    if Ak3[i] == 2:
        a_group[2,i] = gid; a_scale[2,i] = 1.0
        j = A2B3[i]
        if j is not None and Bk3[j] == 2:
            b_group[2,j] = gid; b_scale[2,j] = exact_float(sB3[j])
        gu3.append(max(Frac(0,1), Ab3[i][1]))
        gid += 1
for j in range(256):
    if Bk3[j] == 2 and b_group[2,j] == 0:
        b_group[2,j] = gid; b_scale[2,j] = 1.0
        gu3.append(max(Frac(0,1), Bb3[j][1]))
        gid += 1
K3 = gid - K1 - K2

def mk3(kind, e, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', e)
    return ('g3', (int(group), Frac(scale)))

exprs3 = [mk3(Ak3[i], Ae3[i], a_group[2,i], a_scale[2,i]) for i in range(256)] + \
         [mk3(Bk3[j], Be3[j], b_group[2,j], b_scale[2,j]) for j in range(256)]

# Output
def compOut(Wr, b, ex, K1, K2, K3):
    c = Frac(b, M)
    x = [Frac(0,1)]*16
    g1 = [Frac(0,1)]*K1
    g2 = [Frac(0,1)]*K2
    g3 = [Frac(0,1)]*K3
    for jj, e in enumerate(ex):
        w = Frac(Wr[jj], M)
        if w == 0: continue
        if e[0] == 'zero': pass
        elif e[0] == 'lin':
            cc, xx, gc1, gc2 = e[1]
            c += w * cc
            for ii in range(16): x[ii] += w * xx[ii]
            for kk in range(K1): g1[kk] += w * gc1[kk]
            for kk in range(K2): g2[kk] += w * gc2[kk]
        elif e[0] == 'g3':
            gi, ss = e[1]
            g3[gi] += w * ss
    return (c, x, g1, g2, g3)

yA = compOut(A_W4[0], A_b4[0], exprs3[:256], K1, K2, K3)
yB = compOut(B_W4[0], B_b4[0], exprs3[256:], K1, K2, K3)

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
    print("Outputs identical! Certificate valid.")
else:
    print("Outputs differ!")

verdict = np.array([1.0] if all_eq else [0.0])
x = np.zeros(16)
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
print(f"K1={K1}, K2={K2}, K3={K3}, total groups={gid}")
print(f"Time: {time.time()-t0:.1f}s")
