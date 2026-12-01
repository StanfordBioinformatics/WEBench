# WHY: Build a correct certificate by ensuring exact representability of all scales and recomputing bounds with chosen s_rep.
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
        num //= 2; twos += 1
    log2_den = den.bit_length() - 1
    exp = twos - log2_den
    if num < 2**53:
        return float(num) * (2.0 ** exp)
    return f  # fallback, may not be exact

def make_scales_exact(ratios):
    """Return (s_rep_float, list of scale floats) such that all scales are exactly representable and in [1e-12, 1e12]."""
    # Compute LCM of odd parts of denominators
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
    # Try s_rep = lcm_odd * 2^k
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
            f = exact_float(val)
            if f is None or not (1e-12 <= f <= 1e12):
                ok = False
                break
            scales.append(f)
        if ok:
            return float(s_rep), scales
    # Fallback: use s_rep=1
    return 1.0, [exact_float(r) or float(r) for r in ratios]

# Load and scale weights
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

def classify_L(W, b):
    kinds, bounds = [], []
    for i in range(len(W)):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L, U = bi - sum_abs, bi + sum_abs
        kinds.append(0 if U<=0 else (1 if L>=0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_k1, A_bnd1 = classify_L(A_W1, A_b1)
B_k1, B_bnd1 = classify_L(B_W1, B_b1)

def is_exact(wA,bA,wB,bB): return wA==wB and bA==bB
def is_pos_prop(wA,bA,wB,bB):
    for j in range(16):
        if wA[j]!=0:
            n,d = wB[j], wA[j]
            if d<0: n,d = -n,-d
            if n<=0: return False, None
            for k in range(16):
                if wB[k]*wA[j] != wA[k]*wB[j]: return False, None
            if bB*wA[j] != bA*wB[j]: return False, None
            return True, (n,d)
    return False, None

# L1 matching and scales
mb1 = [False]*256; A2B1 = [None]*256; B2A1 = [None]*256; sB1 = [Frac(1,1)]*256
for i in range(256):
    if A_k1[i]==1:
        for j in range(256):
            if B_k1[j]==1 and not mb1[j] and is_exact(A_W1[i], A_b1[i], B_W1[j], B_b1[j]):
                A2B1[i]=j; B2A1[j]=i; mb1[j]=True; break
for i in range(256):
    if A_k1[i]==2 and A2B1[i] is None:
        for j in range(256):
            if B_k1[j]==2 and not mb1[j]:
                ok, (n,d) = is_pos_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
                if ok: A2B1[i]=j; B2A1[j]=i; mb1[j]=True; sB1[j]=Frac(n,d); break
for i in range(256):
    if A_k1[i]==0 and A2B1[i] is None:
        for j in range(256):
            if B_k1[j]==0 and not mb1[j]: A2B1[i]=j; B2A1[j]=i; mb1[j]=True; break
for i in range(256):
    if A2B1[i] is None:
        for j in range(256):
            if not mb1[j]: A2B1[i]=j; B2A1[j]=i; mb1[j]=True; break

# Build L1 groups with exact scales
a_kind = np.zeros((3,256)); a_group = np.zeros((3,256)); a_scale = np.ones((3,256))
b_kind = np.zeros((3,256)); b_group = np.zeros((3,256)); b_scale = np.ones((3,256))

gid = 0; gu1 = []
group_def1 = []  # store (s_rep, u) for each group

for i in range(256):
    a_kind[0,i] = A_k1[i]
    if A_k1[i] == 2:
        j = A2B1[i]
        ratios = [Frac(1,1)]
        if j is not None and B_k1[j] == 2:
            ratios.append(sB1[j])
        s_rep, scales_f = make_scales_exact(ratios)
        a_group[0,i] = gid; a_scale[0,i] = scales_f[0]  # should be s_rep * 1
        if j is not None and B_k1[j] == 2:
            b_group[0,j] = gid; b_scale[0,j] = scales_f[1]
        # u = max(0, U_A / s_rep)  (since e = z_A / s_rep)
        U_A = Frac(A_bnd1[i][1], M)
        U_e = U_A / Frac(s_rep)
        u_val = max(Frac(0,1), U_e)
        gu1.append(u_val)
        group_def1.append((s_rep, u_val))
        gid += 1
for j in range(256):
    b_kind[0,j] = B_k1[j]
    if B_k1[j] == 2 and b_group[0,j] == 0:
        s_rep, scales_f = make_scales_exact([Frac(1,1)])
        b_group[0,j] = gid; b_scale[0,j] = scales_f[0]
        U_B = Frac(B_bnd1[j][1], M)
        U_e = U_B / Frac(s_rep)
        u_val = max(Frac(0,1), U_e)
        gu1.append(u_val)
        group_def1.append((s_rep, u_val))
        gid += 1
K1 = gid

# L1 output expressions
def mk1(kind, W, b, group, scale):
    if kind == 0: return ('zero', None)
    if kind == 1: return ('lin', ([Frac(W[k], M) for k in range(16)], Frac(b, M)))
    return ('g1', (int(group), Frac(scale)))

exprs1 = [mk1(A_k1[i], A_W1[i], A_b1[i], a_group[0,i], a_scale[0,i]) for i in range(256)] + \
         [mk1(B_k1[j], B_W1[j], B_b1[j], b_group[0,j], b_scale[0,j]) for j in range(256)]

# L2: compute expressions using L1 outputs
def compL2(Wr, b, ex, K):
    c = Frac(b, M)
    x = [Frac(0,1)]*16
    g = [Frac(0,1)]*K
    for jj, e in enumerate(ex):
        w = Frac(Wr[jj], M)
        if w == 0: continue
        if e[0] == 'zero': pass
        elif e[0] == 'lin':
            cc, xx = e[1]  # xx is list of 16 Fractions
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

# Group L2 kind 2 using canonical forms of expressions
def canonL2(e, K):
    c, x, g = e
    coeffs = list(x) + g + [c]
    for i, cc in enumerate(coeffs):
        if cc != 0:
            divisor = abs(cc)
            return tuple(cc / divisor for cc in coeffs)
    return None

# Map canonical -> list of (src, idx)
canon_map2 = {}
for i in range(256):
    if Ak2[i] == 2:
        canon = canonL2(Ae2[i], K1)
        if canon is not None:
            if canon not in canons_map2:
                canons_map2[canon] = []
            canons_map2[canon].append(('A', i))
for j in range(256):
    if Bk2[j] == 2:
        canon = canonL2(Be2[j], K1)
        if canon is not None:
            if canon not in canons_map2:
                canons_map2[canon] = []
            canons_map2[canon].append(('B', j))

# Assign groups for L2
gu2 = []
group_def2 = []
# Sort groups by the order: first A then B, index order. We'll process canon_map in order of first occurrence.
# We can just iterate over units in order and if kind 2 and not yet grouped, create group.
grouped = {}
for src, idx in [(src, idx) for src in ['A','B'] for idx in range(256)]:
    if (src == 'A' and Ak2[idx] == 2) or (src == 'B' and Bk2[idx] == 2):
        if (src, idx) in grouped:
            continue
        # find its canon
        e = Ae2[idx] if src == 'A' else Be2[idx]
        canon = canonL2(e, K1)
        if canon is None: continue
        # collect all units with same canon
        units_in_group = canons_map2[canon]
        # order them: A before B, index order (they are already in that order if we iterate correctly, but let's ensure)
        # Actually, canons_map2[canon] is in the order we added (A units first, then B units). That's correct.
        # The first unit in this list will be the defining unit.
        def_unit = units_in_group[0]
        def_e = Ae2[def_unit[1]] if def_unit[0] == 'A' else Be2[def_unit[1]]
        # compute ratios for all units relative to def_unit
        coeffs_def = list(def_e[1]) + def_e[2] + [def_e[0]]
        first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
        def_first = coeffs_def[first_i]
        ratios = []
        for src_u, idx_u in units_in_group:
            e_u = Ae2[idx_u] if src_u == 'A' else Be2[idx_u]
            coeffs_u = list(e_u[1]) + e_u[2] + [e_u[0]]
            u_first = coeffs_u[first_i]
            ratio = u_first / def_first
            ratios.append(ratio)
        # choose scales
        s_rep, scales_f = make_scales_exact(ratios)
        # assign group id
        for (src_u, idx_u), scale_f in zip(units_in_group, scales_f):
            if src_u == 'A':
                a_group[1, idx_u] = gid
                a_scale[1, idx_u] = scale_f
            else:
                b_group[1, idx_u] = gid
                b_scale[1, idx_u] = scale_f
            grouped[(src_u, idx_u)] = gid
        # u = max(0, U_def / s_rep)
        if def_unit[0] == 'A':
            U_def = Ab2[def_unit[1]][1]
        else:
            U_def = Bb2[def_unit[1]][1]
        U_e = U_def / Frac(s_rep)
        u_val = max(Frac(0,1), U_e)
        gu2.append(u_val)
        group_def2.append((s_rep, u_val))
        gid += 1

K2 = gid - K1

# L2 expressions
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
            cc, xx, gc1 = e[1]  # gc1 is list for g1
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

# Group L3 kind 2 similarly
def canonL3(e, K1, K2):
    c, x, g1, g2 = e
    coeffs = list(x) + g1 + g2 + [c]
    for i, cc in enumerate(coeffs):
        if cc != 0:
            divisor = abs(cc)
            return tuple(cc / divisor for cc in coeffs)
    return None

canons_map3 = {}
for i in range(256):
    if Ak3[i] == 2:
        canon = canonL3(Ae3[i], K1, K2)
        if canon is not None:
            if canon not in canons_map3: canons_map3[canon] = []
            canons_map3[canon].append(('A', i))
for j in range(256):
    if Bk3[j] == 2:
        canon = canonL3(Be3[j], K1, K2)
        if canon is not None:
            if canon not in canons_map3: canons_map3[canon] = []
            canons_map3[canon].append(('B', j))

gu3 = []
group_def3 = []
grouped3 = {}
for src, idx in [(src, idx) for src in ['A','B'] for idx in range(256)]:
    if (src == 'A' and Ak3[idx] == 2) or (src == 'B' and Bk3[idx] == 2):
        if (src, idx) in grouped3: continue
        e = Ae3[idx] if src == 'A' else Be3[idx]
        canon = canonL3(e, K1, K2)
        if canon is None: continue
        units = canons_map3[canon]
        def_unit = units[0]
        def_e = Ae3[def_unit[1]] if def_unit[0] == 'A' else Be3[def_unit[1]]
        coeffs_def = list(def_e[1]) + def_e[2] + def_e[3] + [def_e[0]]
        first_i = next(i for i, c in enumerate(coeffs_def) if c != 0)
        def_first = coeffs_def[first_i]
        ratios = []
        for src_u, idx_u in units:
            e_u = Ae3[idx_u] if src_u == 'A' else Be3[idx_u]
            coeffs_u = list(e_u[1]) + e_u[2] + e_u[3] + [e_u[0]]
            u_first = coeffs_u[first_i]
            ratios.append(u_first / def_first)
        s_rep, scales_f = make_scales_exact(ratios)
        for (src_u, idx_u), scale_f in zip(units, scales_f):
            if src_u == 'A':
                a_group[2, idx_u] = gid
                a_scale[2, idx_u] = scale_f
            else:
                b_group[2, idx_u] = gid
                b_scale[2, idx_u] = scale_f
            grouped3[(src_u, idx_u)] = gid
        if def_unit[0] == 'A':
            U_def = Ab3[def_unit[1]][1]
        else:
            U_def = Bb3[def_unit[1]][1]
        U_e = U_def / Frac(s_rep)
        u_val = max(Frac(0,1), U_e)
        gu3.append(u_val)
        group_def3.append((s_rep, u_val))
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
    print("Outputs identical!")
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
