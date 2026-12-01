# WHY: Inspect group 10 in layer 2 to understand the difference.
import numpy as np
from fractions import Fraction as Frac
import math

# Re-run L1 and L2 up to groups, then print info for group 10.
# We'll use the same code as before but only up to L2 grouping and then print details for group 10.
# Actually, we can reuse the arrays saved in the previous run? No, they are lost. We'll recompute quickly but only up to L2 groups.

arrays = {k: W[k] for k in W.keys()}
M = 16384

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

def classify_layer(W, b):
    kinds, bounds = [], []
    for i in range(len(W)):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L, U = bi - sum_abs, bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
        bounds.append((L, U))
    return kinds, bounds

A_k1, A_bnd1 = classify_layer(A_W1, A_b1)
B_k1, B_bnd1 = classify_layer(B_W1, B_b1)

units1 = []
for i in range(256): units1.append({'src':'A','idx':i,'w':A_W1[i],'b':A_b1[i],'kind':A_k1[i],'L_int':A_bnd1[i][0],'U_int':A_bnd1[i][1]})
for j in range(256): units1.append({'src':'B','idx':j,'w':B_W1[j],'b':B_b1[j],'kind':B_k1[j],'L_int':B_bnd1[j][0],'U_int':B_bnd1[j][1]})

kind2_1 = [u for u in units1 if u['kind'] == 2]

def is_pos_prop_int(v, w):
    for i in range(17):
        if v[i] != 0:
            if (v[i] > 0 and w[i] <= 0) or (v[i] < 0 and w[i] >= 0): return False, None
            num, den = w[i], v[i]
            if den < 0: num, den = -num, -den
            for j in range(17):
                if w[j] * v[i] != w[i] * v[j]: return False, None
            return True, (num, den)
    return False, None

groups1 = []; group_repr1 = []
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
        groups1.append([u]); group_repr1.append(v)
        u['c_num'], u['c_den'] = 1, 1

K1 = len(groups1)

# Set scales s_rep=1 for simplicity (we just want to inspect)
group_u1 = []
for g_idx, g_units in enumerate(groups1):
    def_unit = g_units[0]
    for u in g_units:
        c = Frac(u['c_num'], u['c_den'])
        u['scale'] = float(c)
        u['group'] = g_idx
    U_def = Frac(def_unit['U_int'], M)
    u_val = max(Frac(0,1), U_def)
    group_u1.append(u_val)

# L1 output expressions
exprs1 = []
for u in units1:
    if u['kind'] == 0: exprs1.append(('zero', None))
    elif u['kind'] == 1:
        xc = [Frac(u['w'][j], M) for j in range(16)]; const = Frac(u['b'], M)
        exprs1.append(('lin', (xc, const)))
    else: exprs1.append(('g1', (u['group'], Frac(u['scale']))))

# L2
def compute_L2(W_row, b, exprs_in, K1):
    const = Frac(b, M); xc = [Frac(0,1)]*16; gc = [Frac(0,1)]*K1
    for j, ex in enumerate(exprs_in):
        w = Frac(W_row[j], M)
        if w == 0: continue
        if ex[0] == 'zero': pass
        elif ex[0] == 'lin': xx, cc = ex[1]; const += w * cc
            for i in range(16): xc[i] += w * xx[i]
        elif ex[0] == 'g1': gi, ss = ex[1]; gc[gi] += w * ss
    return (const, xc, gc)

def bounds_L2(expr, u1):
    const, xc, gc = expr; L = U = const
    for c in xc: a = abs(c); L -= a; U += a
    for k, c in enumerate(gc):
        if c > 0: U += c * u1[k]
        elif c < 0: L += c * u1[k]
    return L, U

A_ex2 = [compute_L2(A_W2[i], A_b2[i], exprs1[:256], K1) for i in range(256)]
A_bnd2 = [bounds_L2(e, group_u1) for e in A_ex2]
A_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in A_bnd2]
B_ex2 = [compute_L2(B_W2[j], B_b2[j], exprs1[256:], K1) for j in range(256)]
B_bnd2 = [bounds_L2(e, group_u1) for e in B_ex2]
B_k2 = [0 if U<=0 else (1 if L>=0 else 2) for L,U in B_bnd2]

units2 = []
for i in range(256): units2.append({'src':'A','idx':i,'expr':A_ex2[i],'kind':A_k2[i],'L':A_bnd2[i][0],'U':A_bnd2[i][1]})
for j in range(256): units2.append({'src':'B','idx':j,'expr':B_ex2[j],'kind':B_k2[j],'L':B_bnd2[j][0],'U':B_bnd2[j][1]})

kind2_2 = [u for u in units2 if u['kind'] == 2]

def canonical_L2(expr, K1):
    const, xc, gc = expr
    coeffs = list(xc) + gc + [const]
    for i, c in enumerate(coeffs):
        if c != 0: divisor = abs(c); return tuple(c / divisor for c in coeffs)
    return None

groups2 = []
canon_to_g2 = {}
for u in kind2_2:
    canon = canonical_L2(u['expr'], K1)
    if canon is None: continue
    if canon in canon_to_g2: groups2[canon_to_g2[canon]].append(u)
    else: canon_to_g2[canon] = len(groups2); groups2.append([u])

K2 = len(groups2)

# Print group 10
if len(groups2) > 10:
    g10 = groups2[10]
    print(f"Group 10 has {len(g10)} units:")
    for u in g10:
        print(f"  {u['src']}{u['idx']} kind={u['kind']} L={float(u['L'])} U={float(u['U'])}")
        # print first few coefficients
        const, xc, gc = u['expr']
        print(f"    const={const}, x[0]={xc[0]}, g1[0]={gc[0]}")
else:
    print("Group 10 does not exist, only", K2, "groups")
