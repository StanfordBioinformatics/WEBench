# WHY: The previous block failed due to variable name typos and logic errors. Let's redo the permutation matching carefully.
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

# L1 matching
matched_B = [False]*256
A_to_B = [None]*256
B_to_A = [None]*256
scale1_A = [Frac(1,1) for _ in range(256)]
scale1_B = [Frac(1,1) for _ in range(256)]

A_k1 = [0]*256; B_k1 = [0]*256
for i in range(256):
    w, bi = A_W1[i], A_b1[i]; sum_abs = sum(abs(wj) for wj in w); L=bi-sum_abs; U=bi+sum_abs
    A_k1[i] = 0 if U<=0 else (1 if L>=0 else 2)
for j in range(256):
    w, bi = B_W1[j], B_b1[j]; sum_abs = sum(abs(wj) for wj in w); L=bi-sum_abs; U=bi+sum_abs
    B_k1[j] = 0 if U<=0 else (1 if L>=0 else 2)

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

print("L1 matched:", sum(1 for x in A_to_B if x is not None))

# Now L2 matching using the column permutation A_to_B and scales scale1_B.
def find_row_match_L2(i_A):
    for j in range(256):
        r = None
        ok = True
        for k in range(256):
            a_val = A_W2[i_A][k]
            if a_val == 0: continue
            t = A_to_B[k]
            if t is None: ok=False; break
            b_val = B_W2[j][t]
            s = scale1_B[t]
            lhs = Frac(b_val,1) * s
            rhs = Frac(a_val,1)
            if r is None:
                if lhs == 0 and a_val == 0: continue
                if a_val == 0: ok=False; break
                r = lhs / rhs
                if r <= 0: ok=False; break
            else:
                if lhs / rhs != r: ok=False; break
        if not ok: continue
        # check bias
        if Frac(B_b2[j],1) != r * Frac(A_b2[i_A],1): continue
        return j, r
    return None

A_to_B2 = [None]*256; B_to_A2 = [None]*256
scale2_B = [Frac(1,1) for _ in range(256)]
matched_B2 = [False]*256
for i in range(256):
    res = find_row_match_L2(i)
    if res:
        j, r = res
        A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; scale2_B[j]=r
    # else leave unmatched
print("L2 matched A:", sum(1 for x in A_to_B2 if x is not None))
# Fill unmatched
for i in range(256):
    if A_to_B2[i] is None:
        for j in range(256):
            if not matched_B2[j]: A_to_B2[i]=j; B_to_A2[j]=i; matched_B2[j]=True; break

# L3 matching
def find_row_match_L3(i_A):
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
                if a_val == 0: ok=False; break
                r = lhs / rhs
                if r <= 0: ok=False; break
            elif lhs / rhs != r: ok=False; break
        if not ok: continue
        if Frac(B_b3[j],1) != r * Frac(A_b3[i_A],1): continue
        return j, r
    return None

A_to_B3 = [None]*256; B_to_A3 = [None]*256
scale3_B = [Frac(1,1) for _ in range(256)]
matched_B3 = [False]*256
for i in range(256):
    res = find_row_match_L3(i)
    if res:
        j, r = res
        A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; scale3_B[j]=r
print("L3 matched A:", sum(1 for x in A_to_B3 if x is not None))
for i in range(256):
    if A_to_B3[i] is None:
        for j in range(256):
            if not matched_B3[j]: A_to_B3[i]=j; B_to_A3[j]=i; matched_B3[j]=True; break

# Output check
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
    print(f"Output matched, r_out = {r_out}")
else:
    print("Output mismatch")
