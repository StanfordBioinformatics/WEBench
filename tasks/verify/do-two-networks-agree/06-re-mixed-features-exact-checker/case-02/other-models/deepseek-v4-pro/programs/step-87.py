# WHY: Check if there is a permutation making A_W2 and B_W2 proportional row-wise.
import numpy as np
from fractions import Fraction

A_W2 = W['A_W2']; A_b2 = W['A_b2']
B_W2 = W['B_W2']; B_b2 = W['B_b2']

def get_vec(W, b, i):
    return [Fraction.from_float(float(b[i]))] + [Fraction.from_float(float(v)) for v in W[i]]

A_vecs = [get_vec(A_W2, A_b2, i) for i in range(256)]
B_vecs = [get_vec(B_W2, B_b2, i) for i in range(256)]

used_A = set()
matches = []
for iB, vecB in enumerate(B_vecs):
    found = False
    for iA in range(256):
        if iA in used_A: continue
        vecA = A_vecs[iA]
        ratio = None
        ok = True
        for a, b in zip(vecA, vecB):
            if a == 0 and b == 0: continue
            if a == 0 or b == 0:
                ok = False; break
            r = b / a
            if ratio is None: ratio = r
            elif ratio != r:
                ok = False; break
        if ok and ratio is not None and ratio > 0:
            matches.append((iB, iA, ratio))
            used_A.add(iA)
            found = True
            break
    if not found:
        matches.append((iB, None, None))
print("Matched B rows in W2:", sum(1 for m in matches if m[1] is not None))
unmatched_A = [i for i in range(256) if i not in used_A]
unmatched_B = [i for i, (_, ia, _) in enumerate(matches) if ia is None]
print("Unmatched A:", len(unmatched_A), "Unmatched B:", len(unmatched_B))
# Check if unmatched rows are all-zero?
for i in unmatched_A[:5]:
    print(f" A2[{i}] norm: {np.linalg.norm(A_W2[i])}, bias: {A_b2[i]}")
for i in unmatched_B[:5]:
    print(f" B2[{i}] norm: {np.linalg.norm(B_W2[i])}, bias: {B_b2[i]}")
