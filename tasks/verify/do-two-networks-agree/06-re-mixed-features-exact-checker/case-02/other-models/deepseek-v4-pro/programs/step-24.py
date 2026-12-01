# WHY: find exact scaled matches between A and B layer 1 units using Fractions
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

# Convert to list of Fractions
def row_to_fracs(row):
    return [Fraction.from_float(v) for v in row]

A1_rows = [row_to_fracs(A_W1[i]) for i in range(256)]
A1_bias = [Fraction.from_float(A_b1[i]) for i in range(256)]
B1_rows = [row_to_fracs(B_W1[i]) for i in range(256)]
B1_bias = [Fraction.from_float(B_b1[i]) for i in range(256)]

# For each B unit, find matching A unit and scale
matches = []  # (iB, iA, scale)
unmatched_A = set(range(256))
for iB in range(256):
    found = None
    for iA in unmatched_A:
        # check if exists scale s>0 such that B_row = s * A_row and B_bias = s * A_bias
        rowA = A1_rows[iA]
        biasA = A1_bias[iA]
        rowB = B1_rows[iB]
        biasB = B1_bias[iB]
        # Determine s from first non-zero element
        s = None
        ok = True
        for j in range(16):
            a = rowA[j]
            b = rowB[j]
            if a == 0 and b == 0:
                continue
            if a == 0 or b == 0:
                ok = False
                break
            # s = b / a
            cand = b / a
            if s is None:
                s = cand
            elif s != cand:
                ok = False
                break
        if not ok or s is None:
            # maybe both all-zero? then any s works, but check bias
            if all(a==0 for a in rowA) and all(b==0 for b in rowB):
                if biasA == 0 and biasB == 0:
                    s = Fraction(1,1)
                elif biasA != 0 and biasB != 0:
                    s = biasB / biasA
                    if s <= 0:
                        ok = False
                elif biasA == 0 and biasB == 0:
                    s = Fraction(1,1)
                else:
                    ok = False
            else:
                ok = False
        if ok and s is not None and s > 0:
            # also check bias: biasB == s * biasA?
            if biasB == s * biasA:
                found = (iA, s)
                break
    if found:
        iA, s = found
        matches.append((iB, iA, s))
        unmatched_A.remove(iA)
    else:
        matches.append((iB, None, None))

print("Matched B units:", sum(1 for m in matches if m[1] is not None))
print("Unmatched B units:", sum(1 for m in matches if m[1] is None))
print("Unmatched A units:", len(unmatched_A))
# If all matched, then we have a perfect scaled permutation.
