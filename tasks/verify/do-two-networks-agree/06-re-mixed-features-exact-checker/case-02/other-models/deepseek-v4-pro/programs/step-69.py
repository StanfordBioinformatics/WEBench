# WHY: Build a mapping from B1 to A1 for all units (kind 0,1,2) to express B1 outputs in terms of A1 outputs.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def kind_of(row, bias):
    L = bias - np.sum(np.abs(row))
    U = bias + np.sum(np.abs(row))
    if U <= 0: return 0
    if L >= 0: return 1
    return 2

kinds_A1 = np.array([kind_of(A_W1[i], A_b1[i]) for i in range(256)])
kinds_B1 = np.array([kind_of(B_W1[i], B_b1[i]) for i in range(256)])
print("A1 kinds: 0:", (kinds_A1==0).sum(), "1:", (kinds_A1==1).sum(), "2:", (kinds_A1==2).sum())
print("B1 kinds: 0:", (kinds_B1==0).sum(), "1:", (kinds_B1==1).sum(), "2:", (kinds_B1==2).sum())

# For kind 2, find proportional matches
# Convert to Fractions for exactness
def to_frac_vec(row, bias):
    return [Fraction.from_float(float(bias))] + [Fraction.from_float(float(v)) for v in row]

A1_vecs = [to_frac_vec(A_W1[i], A_b1[i]) for i in range(256)]
B1_vecs = [to_frac_vec(B_W1[i], B_b1[i]) for i in range(256)]

matched_B_to_A = {}
used_A = set()
for iB in range(256):
    if kinds_B1[iB] != 2: continue
    vecB = B1_vecs[iB]
    for iA in range(256):
        if iA in used_A: continue
        if kinds_A1[iA] != 2: continue
        vecA = A1_vecs[iA]
        ratio = None
        ok = True
        for a, b in zip(vecA, vecB):
            if a == 0 and b == 0: continue
            if a == 0 or b == 0: ok=False; break
            r = b / a
            if ratio is None: ratio = r
            elif ratio != r: ok=False; break
        if ok and ratio is not None and ratio > 0:
            matched_B_to_A[iB] = (iA, ratio)
            used_A.add(iA)
            break
print("Matched kind 2 B->A:", len(matched_B_to_A))
unmatched_B2 = [i for i in range(256) if kinds_B1[i]==2 and i not in matched_B_to_A]
unmatched_A2 = [i for i in range(256) if kinds_A1[i]==2 and i not in used_A]
print("Unmatched kind 2 A:", len(unmatched_A2), "indices:", unmatched_A2)
print("Unmatched kind 2 B:", len(unmatched_B2), "indices:", unmatched_B2)
# Check their actual bounds
for i in unmatched_A2:
    L = A_b1[i] - np.sum(np.abs(A_W1[i]))
    U = A_b1[i] + np.sum(np.abs(A_W1[i]))
    print(f" A{i}: L={L}, U={U}, kind={kinds_A1[i]}")
for i in unmatched_B2:
    L = B_b1[i] - np.sum(np.abs(B_W1[i]))
    U = B_b1[i] + np.sum(np.abs(B_W1[i]))
    print(f" B{i}: L={L}, U={U}, kind={kinds_B1[i]}")
