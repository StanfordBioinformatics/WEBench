# WHY: Find the consistent permutation and scaling across layers to build the certificate.
import numpy as np
from fractions import Fraction as Frac
import math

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

def classify_L(W,b):
    kinds = []
    for i in range(256):
        w, bi = W[i], b[i]
        sum_abs = sum(abs(wj) for wj in w)
        L, U = bi - sum_abs, bi + sum_abs
        kinds.append(0 if U <= 0 else (1 if L >= 0 else 2))
    return kinds

A_k1 = classify_L(A_W1, A_b1)
B_k1 = classify_L(B_W1, B_b1)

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

# L1 matching and scales
matched_B = [False]*256
A_to_B = [None]*256
B_to_A = [None]*256
scale1_A = [1]*256  # scale for A unit (always 1)
scale1_B = [1]*256  # scale for B unit (c if kind 2, else 1)

for i in range(256):
    if A_k1[i] == 1:
        for j in range(256):
            if B_k1[j] == 1 and not matched_B[j] and is_exact(A_W1[i], A_b1[i], B_W1[j], B_b1[j]):
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_k1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 2 and not matched_B[j]:
                ok, (n,d) = is_prop(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
                if ok:
                    A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True
                    scale1_B[j] = Frac(n,d)
                    break
for i in range(256):
    if A_k1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_k1[j] == 0 and not matched_B[j]:
                A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break
for i in range(256):
    if A_to_B[i] is None:
        for j in range(256):
            if not matched_B[j]: A_to_B[i]=j; B_to_A[j]=i; matched_B[j]=True; break

print("L1 matched A:", sum(1 for x in A_to_B if x is not None))

# For each A unit, we have its scale (1). For each B unit, scale = scale1_B[j].
# Now layer 2: find row permutation such that weight matrices match under column permutation and scaling.
# For A row i, we want to find B row j and a positive ratio r (row scale) such that for all k:
# B_W2[j][A_to_B[k]] * scale1_B[A_to_B[k]] == r * A_W2[i][k]  (since scale_A=1)
# Actually, from earlier: B_W2[j][t] * scale_t = r * A_W2[i][k] where t = A_to_B[k], scale_t = scale1_B[t].
# So we check consistency of r = B_W2[j][A_to_B[k]] * scale1_B[A_to_B[k]] / A_W2[i][k] for non-zero A_W2[i][k].

def find_row_match_L2(i_A, B_W2, A_W2, A_to_B, scale1_B, B_kinds):
    # returns (j_B, r) or None
    for j in range(256):
        r = None
        ok = True
        for k in range(256):
            a_val = A_W2[i_A][k]
            if a_val == 0:
                continue
            t = A_to_B[k]
            if t is None:
                ok = False; break
            b_val = B_W2[j][t]
            s = scale1_B[t]
            # required: b_val * s = r * a_val
            # so r = (b_val * s) / a_val
            # Since we are in integers (with Fractions for s), compute as Fraction.
            # b_val and a_val are integers. s is Fraction.
            lhs = Frac(b_val, 1) * s
            rhs = Frac(a_val, 1)
            if lhs == 0 and a_val == 0: continue
            if a_val == 0: ok=False; break
            if r is None:
                r = lhs / rhs
                if r <= 0: ok=False; break
            else:
                if lhs / rhs != r: ok=False; break
        if not ok: continue
        # check bias: B_b2[j] *? The bias doesn't have scaling factor from previous layer. The bias must satisfy:
        # B_b2[j] = r * A_b2[i_A]  (since bias is not multiplied by scale_t)
        # Actually, the pre-activation is: sum_t B_W2[j][t] * out_B(t) + B_b2[j].
        # out_B(t) = scale_t * g (or z if kind 1). For kind 1, out_B(t) = z_B(t) = z_A(k) (since exact match and scale=1). For kind 0, out=0.
        # The bias B_b2[j] must equal r * A_b2[i_A] for the expressions to be proportional? Wait, if we have out_B(t) = scale_t * out_A(k), then the sum part becomes r * sum_k A_W2[i_A][k] * out_A(k). So we need B_b2[j] = r * A_b2[i_A].
        # Check:
        if Frac(B_b2[j], 1) != r * Frac(A_b2[i_A], 1):
            continue
        # Also need kind compatibility: if r == 1 and exact match? For kind 1, we need r == 1. For kind 2, r > 0.
        # We'll just accept any positive r for now; later classification will determine kind.
        return j, r
    return None

A_to_B2 = [None]*256
B_to_A2 = [None]*256
row_scale2_A = [1]*256  # scale for A row (always 1)
row_scale2_B = [1]*256
matched_B2 = [False]*256

for i in range(256):
    res = find_row_match_L2(i, B_W2, A_W2, A_to_B, scale1_B, B_k1)
    if res is not None:
        j, r = res
        A_to_B2[i] = j
        B_to_A2[j] = i
        matched_B2[j] = True
        row_scale2_B[j] = r
    else:
        print(f"L2 A row {i} unmatched")

print("L2 matched A rows:", sum(1 for x in A_to_B2 if x is not None))
# For unmatched, we can try to match remaining B rows to A rows with some fallback.
for i in range(256):
    if A_to_B2[i] is None:
        for j in range(256):
            if not matched_B2[j]:
                A_to_B2[i] = j; B_to_A2[j] = i; matched_B2[j] = True; row_scale2_B[j] = Frac(1,1); break

print("L2 total matched A:", sum(1 for x in A_to_B2 if x is not None))

# Now layer 3 similarly, using the L2 permutation and scales.
# For L3, we need the scales of L2 outputs. For A L2 unit i, its scale is 1 (we set). For B L2 unit j, its scale is row_scale2_B[j] (if kind 2) or 1 (if kind 1). We don't know kinds yet, but we can compute later. For matching, we assume the same logic: out_B(j) = scale_j * out_A(pi^{-1}(j))? Actually, we have row matching: B L2 unit j corresponds to A L2 unit B_to_A2[j]. The output of B L2 unit j is scale_j * g (or z if kind 1). So we need scale_j = row_scale2_B[j] (which is the r we found). For kind 1, r must be 1. For kind 0, output 0.
# So we can define scale2_B[j] = row_scale2_B[j] (as Fraction). For A, scale2_A[i] = 1.

# Now L3: find row matching such that for A row i, B row j, and all k:
# B_W3[j][A_to_B2[k]] * scale2_B[A_to_B2[k]] == r3 * A_W3[i][k]  and B_b3[j] == r3 * A_b3[i].

def find_row_match_L3(i_A, B_W3, A_W3, A_to_B2, scale2_B):
    for j in range(256):
        r = None
        ok = True
        for k in range(256):
            a_val = A_W3[i_A][k]
            if a_val == 0: continue
            t = A_to_B2[k]
            if t is None: ok=False; break
            b_val = B_W3[j][t]
            s = scale2_B[t]
            lhs = Frac(b_val,1) * s
            rhs = Frac(a_val,1)
            if r is None:
                r = lhs / rhs
                if r <= 0: ok=False; break
            elif lhs / rhs != r: ok=False; break
        if not ok: continue
        if Frac(B_b3[j],1) != r * Frac(A_b3[i_A],1): continue
        return j, r
    return None

A_to_B3 = [None]*256
B_to_A3 = [None]*256
row_scale3_B = [Frac(1,1)]*256
matched_B3 = [False]*256
for i in range(256):
    res = find_row_match_L3(i, B_W3, A_W3, A_to_B2, scale2_B)
    if res is not None:
        j, r = res
        A_to_B3[i] = j; B_to_A3[j] = i; matched_B3[j] = True; row_scale3_B[j] = r
    else:
        print(f"L3 A row {i} unmatched")
for i in range(256):
    if A_to_B3[i] is None:
        for j in range(256):
            if not matched_B3[j]: A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break

print("L3 matched A:", sum(1 for x in A_to_B3 if x is not None))

# Output layer: only one row. Check if the output weights match under L3 permutation.
# A_W4 is (1,256), B_W4 is (1,256). We need B_W4[0][A_to_B3[k]] * scale3_B[A_to_B3[k]] == r_out * A_W4[0][k] and bias match.
# Since we need final outputs equal, r_out must be 1.
scale3_B = row_scale3_B  # from L3
r_out = None
ok = True
for k in range(256):
    a_val = A_W4[0][k]
    if a_val == 0: continue
    t = A_to_B3[k]
    if t is None: ok=False; break
    b_val = B_W4[0][t]
    s = scale3_B[t]
    lhs = Frac(b_val,1) * s
    rhs = Frac(a_val,1)
    if r_out is None:
        r_out = lhs / rhs
    elif lhs / rhs != r_out:
        ok=False; break
if ok and Frac(B_b4[0],1) == r_out * Frac(A_b4[0],1):
    print(f"Output matched with r_out = {r_out}")
else:
    print("Output match failed")

# If output matched with r_out=1, then we have a consistent permutation/scaling.
# We can now build the certificate.
# For each layer, the kind of each unit is determined by the bounds (as before). We can compute the actual pre-activation expressions using the scales and groups.
# But we need to assign groups: for each layer, each matched pair (A_i, B_j) where both are kind 2, they form a group with A scale 1, B scale = row_scale (for that layer). For kind 1, they are not in a group. For kind 0, not in group.

# Let's compute the actual kinds using the expressions with these scales, to be accurate.
# We already have the scale factors, we can compute the pre-activation expressions for A and B and then bounds.

# We'll do that in a follow-up block if this matching works.
