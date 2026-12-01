# WHY: Complete the certificate with L3 and output using the permutation matching, and save the answer.
import numpy as np
from fractions import Fraction as Frac
import math, time

t0 = time.time()

def exact_float_from_frac(frac):
    f = float(frac)
    if Frac(f) == frac: return f
    num = frac.numerator; den = frac.denominator
    twos = 0
    while num % 2 == 0: num //= 2; twos += 1
    log2_den = den.bit_length() - 1
    exp = twos - log2_den
    if num < 2**53: return float(num) * (2.0 ** exp)
    return f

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

def classify_L1(W,b):
    kinds = []; bounds = []
    for i in range(256):
        w, bi = W[i], b[i]; sum_abs = sum(abs(wj) for wj in w)
        L = bi - sum_abs; U = bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_k1, A_bnd1 = classify_L1(A_W1, A_b1)
B_k1, B_bnd1 = classify_L1(B_W1, B_b1)

def is_exact(wA,bA,wB,bB): return wA == wB and bA == bB
def is_pos_prop(wA,bA,wB,bB):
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

# L1 matching
matched_B = [False]*256; A_to_B = [None]*256; B_to_A = [None]*256
scale_B1 = [Frac(1,1) for _ in range(256)]

for i in range(256):
    if A_k1[i] == 1:
        for j in range(256):
            if B_k1[j] == 1 and not matched_B[j] and is_exact(A_W1[i], A_b1[i], B_W1[j], B_b1[j]):
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_k1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 2 and not matched_B[j]:
                ok, ratio = is_pos_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
                if ok:
                    n,d = ratio; A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; scale_B1[j] = Frac(n,d); break
for i in range(256):
    if A_k1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 0 and not matched_B[j]:
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_to_B[i] is None:
        for j in range(256):
            if not matched_B[j]: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break

# L2 matching
def find_L2_row_match(i_A):
    for j in range(256):
        r = None; ok = True
        for k in range(256):
            a_val = A_W2[i_A][k]
            if a_val == 0: continue
            t = A_to_B[k]
            if t is None: ok=False; break
            b_val = B_W2[j][t]; s = scale_B1[t]
            lhs = Frac(b_val,1) * s; rhs = Frac(a_val,1)
            if r is None:
                if a_val == 0: ok=False; break
                r = lhs / rhs
                if r <= 0: ok=False; break
            elif lhs / rhs != r: ok=False; break
        if not ok: continue
        if Frac(B_b2[j],1) != r * Frac(A_b2[i_A],1): continue
        return j, r
    return None

A_to_B2 = [None]*256; B_to_A2 = [None]*256; scale_B2 = [Frac(1,1) for _ in range(256)]
matched_B2 = [False]*256
for i in range(256):
    res = find_L2_row_match(i)
    if res: j,r = res; A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; scale_B2[j]=r
for i in range(256):
    if A_to_B2[i] is None:
        for j in range(256):
            if not matched_B2[j]: A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break

# L3 matching
def find_L3_row_match(i_A):
    for j in range(256):
        r = None; ok = True
        for k in range(256):
            a_val = A_W3[i_A][k]
            if a_val == 0: continue
            t = A_to_B2[k]
            if t is None: ok=False; break
            b_val = B_W3[j][t]; s = scale_B2[t]
            lhs = Frac(b_val,1) * s; rhs = Frac(a_val,1)
            if r is None:
                if a_val == 0: ok=False; break
                r = lhs / rhs
                if r <= 0: ok=False; break
            elif lhs / rhs != r: ok=False; break
        if not ok: continue
        if Frac(B_b3[j],1) != r * Frac(A_b3[i_A],1): continue
        return j, r
    return None

A_to_B3 = [None]*256; B_to_A3 = [None]*256; scale_B3 = [Frac(1,1) for _ in range(256)]
matched_B3 = [False]*256
for i in range(256):
    res = find_L3_row_match(i)
    if res: j,r = res; A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; scale_B3[j]=r
for i in range(256):
    if A_to_B3[i] is None:
        for j in range(256):
            if not matched_B3[j]: A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break

# Output match check
r_out = None; ok_out = True
for k in range(256):
    a_val = A_W4[0][k]
    if a_val == 0: continue
    t = A_to_B3[k]
    if t is None: ok_out=False; break
    b_val = B_W4[0][t]; s = scale_B3[t]
    lhs = Frac(b_val,1) * s; rhs = Frac(a_val,1)
    if r_out is None: r_out = lhs / rhs
    elif lhs / rhs != r_out: ok_out=False; break
if ok_out and Frac(B_b4[0],1) == r_out * Frac(A_b4[0],1):
    print(f"Output matched, r_out = {r_out}")
else:
    print("Output mismatch, r_out =", r_out)

# Now build certificate arrays
a_kind = np.zeros((3,256)); a_group = np.zeros((3,256)); a_scale = np.ones((3,256))
b_kind = np.zeros((3,256)); b_group = np.zeros((3,256)); b_scale = np.ones((3,256))

# L1
gid = 0; group_u1 = []
for i in range(256):
    a_kind[0,i] = A_k1[i]
    if A_k1[i] == 2:
        a_group[0,i] = gid; a_scale[0,i] = 1.0
        j = A_to_B[i]
        if j is not None and B_k1[j] == 2:
            b_group[0,j] = gid; b_scale[0,j] = exact_float_from_frac(scale_B1[j])
        U = Frac(A_bnd1[i][1], M); group_u1.append(max(Frac(0,1), U)); gid += 1
for j in range(256):
    b_kind[0,j] = B_k1[j]
    if B_k1[j] == 2 and b_group[0,j] == 0:
        b_group[0,j] = gid; b_scale[0,j] = 1.0
        U = Frac(B_bnd1[j][1], M); group_u1.append(max(Frac(0,1), U)); gid += 1
K1 = gid

# L1 expressions
def mk_expr1(kind, W, b, group, scale):
    if kind==0: return ('zero',None)
    if kind==1: return ('lin',([Frac(W[k],M) for k in range(16)], Frac(b,M)))
    return ('g1',(int(group),Frac(scale)))

exprs1 = [mk_expr1(A_k1[i], A_W1[i], A_b1[i], a_group[0,i], a_scale[0,i]) for i in range(256)] + \
         [mk_expr1(B_k1[j], B_W1[j], B_b1[j], b_group[0,j], b_scale[0,j]) for j in range(256)]

# L2
def compute_L2(W_row, b, exprs_in, K1):
    const = Frac(b,M); xc = [Frac(0,1)]*16; gc = [Frac(0,1)]*K1
    for j,ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w==0: continue
        if ex[0]=='zero': pass
        elif ex[0]=='lin':
            c,x = ex[1]; const += w*c
            for i in range(16): xc[i] += w*x[i]
        elif ex[0]=='g1':
            gi,s = ex[1]; gc[gi] += w*s
    return (const, xc, gc)

def bounds_L2(e, u1):
    const, xc, gc = e; L=U=const
    for c in xc: a=abs(c); L-=a; U+=a
    for k,c in enumerate(gc):
        if c>0: U += c*u1[k]
        elif c<0: L += c*u1[k]
    return L, U

A_ex2 = [compute_L2(A_W2[i], A_b2[i], exprs1[:256], K1) for i in range(256)]
B_ex2 = [compute_L2(B_W2[j], B_b2[j], exprs1[256:], K1) for j in range(256)]
A_bnd2 = [bounds_L2(e, group_u1) for e in A_ex2]
B_bnd2 = [bounds_L2(e, group_u1) for e in B_ex2]
A_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd2]
B_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd2]
for i in range(256): a_kind[1,i]=A_k2[i]; b_kind[1,i]=B_k2[i]

# L2 groups
group_u2 = []
for i in range(256):
    if A_k2[i]==2:
        a_group[1,i]=gid; a_scale[1,i]=1.0
        j = A_to_B2[i]
        if j is not None and B_k2[j]==2:
            b_group[1,j]=gid; b_scale[1,j]=exact_float_from_frac(scale_B2[j])
        group_u2.append(max(Frac(0,1), A_bnd2[i][1])); gid+=1
for j in range(256):
    if B_k2[j]==2 and b_group[1,j]==0:
        b_group[1,j]=gid; b_scale[1,j]=1.0
        group_u2.append(max(Frac(0,1), B_bnd2[j][1])); gid+=1
K2 = gid - K1

# L2 expressions
def mk_expr2(kind, e, group, scale):
    if kind==0: return ('zero',None)
    if kind==1: return ('lin', e)
    return ('g2',(int(group),Frac(scale)))

exprs2 = [mk_expr2(A_k2[i], A_ex2[i], a_group[1,i], a_scale[1,i]) for i in range(256)] + \
         [mk_expr2(B_k2[j], B_ex2[j], b_group[1,j], b_scale[1,j]) for j in range(256)]

# L3
def compute_L3(W_row, b, exprs_in, K1, K2):
    const = Frac(b,M); xc = [Frac(0,1)]*16; g1c = [Frac(0,1)]*K1; g2c = [Frac(0,1)]*K2
    for j,ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w==0: continue
        if ex[0]=='zero': pass
        elif ex[0]=='lin':
            c,x,gc1 = ex[1]; const += w*c
            for i in range(16): xc[i] += w*x[i]
            for k in range(K1): g1c[k] += w*gc1[k]
        elif ex[0]=='g2':
            gi,s = ex[1]; g2c[gi] += w*s
    return (const, xc, g1c, g2c)

def bounds_L3(e, u1, u2):
    const, xc, g1c, g2c = e; L=U=const
    for c in xc: a=abs(c); L-=a; U+=a
    for k,c in enumerate(g1c):
        if c>0: U += c*u1[k]
        elif c<0: L += c*u1[k]
    for k,c in enumerate(g2c):
        if c>0: U += c*u2[k]
        elif c<0: L += c*u2[k]
    return L, U

A_ex3 = [compute_L3(A_W3[i], A_b3[i], exprs2[:256], K1, K2) for i in range(256)]
B_ex3 = [compute_L3(B_W3[j], B_b3[j], exprs2[256:], K1, K2) for j in range(256)]
A_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in A_ex3]
B_bnd3 = [bounds_L3(e, group_u1, group_u2) for e in B_ex3]
A_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd3]
B_k3 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd3]
for i in range(256): a_kind[2,i]=A_k3[i]; b_kind[2,i]=B_k3[i]

# L3 groups
group_u3 = []
for i in range(256):
    if A_k3[i]==2:
        a_group[2,i]=gid; a_scale[2,i]=1.0
        j = A_to_B3[i]
        if j is not None and B_k3[j]==2:
            b_group[2,j]=gid; b_scale[2,j]=exact_float_from_frac(scale_B3[j])
        group_u3.append(max(Frac(0,1), A_bnd3[i][1])); gid+=1
for j in range(256):
    if B_k3[j]==2 and b_group[2,j]==0:
        b_group[2,j]=gid; b_scale[2,j]=1.0
        group_u3.append(max(Frac(0,1), B_bnd3[j][1])); gid+=1
K3 = gid - K1 - K2

# L3 expressions
def mk_expr3(kind, e, group, scale):
    if kind==0: return ('zero',None)
    if kind==1: return ('lin', e)
    return ('g3',(int(group),Frac(scale)))

exprs3 = [mk_expr3(A_k3[i], A_ex3[i], a_group[2,i], a_scale[2,i]) for i in range(256)] + \
         [mk_expr3(B_k3[j], B_ex3[j], b_group[2,j], b_scale[2,j]) for j in range(256)]

# Output
def compute_out(W_row, b, exprs_in, K1, K2, K3):
    const = Frac(b,M); xc=[Frac(0,1)]*16; g1c=[Frac(0,1)]*K1; g2c=[Frac(0,1)]*K2; g3c=[Frac(0,1)]*K3
    for j,ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w==0: continue
        if ex[0]=='zero': pass
        elif ex[0]=='lin':
            c,x,gc1,gc2 = ex[1]; const += w*c
            for i in range(16): xc[i] += w*x[i]
            for k in range(K1): g1c[k] += w*gc1[k]
            for k in range(K2): g2c[k] += w*gc2[k]
        elif ex[0]=='g3':
            gi,s = ex[1]; g3c[gi] += w*s
    return (const, xc, g1c, g2c, g3c)

yA = compute_out(A_W4[0], A_b4[0], exprs3[:256], K1, K2, K3)
yB = compute_out(B_W4[0], B_b4[0], exprs3[256:], K1, K2, K3)

# Check equality
cA,xA,g1A,g2A,g3A = yA; cB,xB,g1B,g2B,g3B = yB
all_eq = True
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
    print("Outputs identical! Certificate valid.")
else:
    print("Outputs differ! Need to debug further.")
    # Print number of differences
    diffs = 0
    for k in range(K1):
        if g1A[k] != g1B[k]: diffs+=1
    for k in range(K2):
        if g2A[k] != g2B[k]: diffs+=1
    for k in range(K3):
        if g3A[k] != g3B[k]: diffs+=1
    print(f"Total g diffs: {diffs}")

# Save answer
verdict = np.array([1.0] if all_eq else [0.0])
x = np.zeros(16)
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("Saved answer.npz")
print(f"K1={K1}, K2={K2}, K3={K3}, total groups={gid}")
print(f"Time: {time.time()-t0:.1f}s")
