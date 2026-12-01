# WHY: Debug layer 1 unmatched A unit 9 to find if any B unit matches with exact proportionality.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

iA = 9
rowA = A_W1[iA]; biasA = A_b1[iA]
print("A unit 9 weights:", rowA)
print("A unit 9 bias:", biasA)

# Convert to Fractions
rowA_f = [Fraction.from_float(float(v)) for v in rowA]
biasA_f = Fraction.from_float(float(biasA))
print("Fractions bias:", biasA_f)
print("Fractions weights:", rowA_f)

# Search B units for exact match (ratio = 1)
for iB in range(256):
    rowB = B_W1[iB]; biasB = B_b1[iB]
    if np.array_equal(rowA, rowB) and biasA == biasB:
        print(f"Exact match B unit {iB}")
    # Also check proportionality
    # compute ratio
    s = None
    ok = True
    for j in range(16):
        a = rowA_f[j]
        b = Fraction.from_float(float(rowB[j]))
        if a == 0 and b == 0:
            continue
        if a == 0 or b == 0:
            ok = False; break
        cand = b / a
        if s is None:
            s = cand
        elif s != cand:
            ok = False; break
    if ok and s is not None:
        # check bias
        bBias = Fraction.from_float(float(biasB))
        if bBias == s * biasA_f:
            print(f"Proportional match B unit {iB}, s={float(s)}")
