# WHY: Check if all A layer1 units can be matched to B layer1 units via exact proportionality of (bias, weights).
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']

def get_vec(row, bias):
    return [Fraction.from_float(float(bias))] + [Fraction.from_float(float(v)) for v in row]

A_vecs = [get_vec(A_W1[i], A_b1[i]) for i in range(256)]
B_vecs = [get_vec(B_W1[i], B_b1[i]) for i in range(256)]

def normalize(vec):
    for i, v in enumerate(vec):
        if v != 0:
            return tuple(x / v for x in vec)
    return None

A_norm = [normalize(v) for v in A_vecs]
B_norm = [normalize(v) for v in B_vecs]

match = {}
for iA, nA in enumerate(A_norm):
    if nA is None: continue
    for iB, nB in enumerate(B_norm):
        if nA == nB:
            match[iA] = iB
            break
print("Matched A:", len(match))
unmatched_A = [i for i in range(256) if i not in match]
print("Unmatched A:", unmatched_A)
matched_B = set(match.values())
unmatched_B = [i for i in range(256) if i not in matched_B]
print("Unmatched B:", unmatched_B)
# Check if unmatched A are all-zero?
for i in unmatched_A:
    if all(v==0 for v in A_vecs[i]):
        print(f"A{i} all zero")
# Check if unmatched B are all-zero?
for i in unmatched_B:
    if all(v==0 for v in B_vecs[i]):
        print(f"B{i} all zero")
