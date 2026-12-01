# WHY: analyze unmatched units: their kind, and see if they can be matched with different permutation
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def max_min(row, bias):
    abs_sum = np.sum(np.abs(row))
    return bias - abs_sum, bias + abs_sum

kinds_A = []
for i in range(256):
    mn, mx = max_min(A_W1[i], A_b1[i])
    if mx <= 0: kinds_A.append(0)
    elif mn >= 0: kinds_A.append(1)
    else: kinds_A.append(2)
kinds_B = []
for i in range(256):
    mn, mx = max_min(B_W1[i], B_b1[i])
    if mx <= 0: kinds_B.append(0)
    elif mn >= 0: kinds_B.append(1)
    else: kinds_B.append(2)

# Unmatched A indices from previous matching attempt
A1_rows = [[Fraction.from_float(v) for v in A_W1[i]] for i in range(256)]
A1_bias = [Fraction.from_float(A_b1[i]) for i in range(256)]
B1_rows = [[Fraction.from_float(v) for v in B_W1[i]] for i in range(256)]
B1_bias = [Fraction.from_float(B_b1[i]) for i in range(256)]

unmatched_A = []
unmatched_B = []
# re-run matching with exact Fractions
# For each B, find matching A
used_A = set()
matches = []  # (iB, iA, s)
for iB in range(256):
    found = None
    for iA in range(256):
        if iA in used_A: continue
        rowA = A1_rows[iA]; biasA = A1_bias[iA]
        rowB = B1_rows[iB]; biasB = B1_bias[iB]
        # check proportionality
        s = None
        ok = True
        for j in range(16):
            a = rowA[j]; b = rowB[j]
            if a==0 and b==0: continue
            if a==0 or b==0: ok=False; break
            cand = b / a
            if s is None: s = cand
            elif s != cand: ok=False; break
        if not ok: continue
        if s is None:
            # both all zero; check bias
            if biasA == biasB == 0:
                s = Fraction(1,1)
            elif biasA != 0 and biasB != 0:
                s = biasB / biasA
                if s <= 0: ok=False
            else: ok=False
        if ok and s is not None and s > 0 and biasB == s * biasA:
            found = (iA, s)
            used_A.add(iA)
            break
    matches.append((iB, found[0] if found else None, found[1] if found else None))

unmatched_A = [i for i in range(256) if i not in used_A]
unmatched_B = [i for i, (_, ia, _) in enumerate(matches) if ia is None]

print("Unmatched A:", len(unmatched_A), "indices:", unmatched_A)
print("Unmatched B:", len(unmatched_B), "indices:", unmatched_B)
print("Kinds of unmatched A:", [kinds_A[i] for i in unmatched_A])
print("Kinds of unmatched B:", [kinds_B[i] for i in unmatched_B])
