# WHY: search for exact scaled matches between A and B layer 1 units
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def get_ratio(rowA, biasA, rowB, biasB):
    # returns positive Fraction if rowA = r * rowB and biasA = r * biasB
    r = None
    for a, b in zip(rowA, rowB):
        if b != 0:
            cand = Fraction.from_float(a) / Fraction.from_float(b)
            if r is None:
                r = cand
            elif r != cand:
                return None
        elif a != 0:
            return None
    if biasB != 0:
        cand = Fraction.from_float(biasA) / Fraction.from_float(biasB)
        if r is None:
            r = cand
        elif r != cand:
            return None
    elif biasA != 0:
        return None
    if r is None:
        return Fraction(1,1)  # both all zeros
    if r <= 0:
        return None
    return r

matches = []
for i in range(256):
    for j in range(256):
        r = get_ratio(A_W1[i], A_b1[i], B_W1[j], B_b1[j])
        if r is not None:
            matches.append((i, j, r))
print("Number of matches:", len(matches))
# Build mapping
mapped_A = {}
for i,j,r in matches:
    if i not in mapped_A:
        mapped_A[i] = []
    mapped_A[i].append((j, r))
single_A = sum(1 for v in mapped_A.values() if len(v)==1)
print("A units with exactly one match:", single_A)
print("A units with no match:", 256 - len(mapped_A))
# For units with no match, maybe they are always zero? Let's check their bias and weights
no_match_A = [i for i in range(256) if i not in mapped_A]
print("no match A examples:", no_match_A[:10])
# Check their norms
for i in no_match_A[:5]:
    print(f" A{i}: norm W1={np.linalg.norm(A_W1[i]):.4f}, b1={A_b1[i]:.4f}")
