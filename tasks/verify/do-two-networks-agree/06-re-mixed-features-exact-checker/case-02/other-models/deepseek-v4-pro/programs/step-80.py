# WHY: Match kind 1 units in layer 1 between A and B via proportionality.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])

def kind_of(row, bias):
    L = bias - sum(abs(v) for v in row)
    U = bias + sum(abs(v) for v in row)
    if U <= 0: return 0
    if L >= 0: return 1
    return 2

kinds_A = [kind_of(A_W1[i], A_b1[i]) for i in range(256)]
kinds_B = [kind_of(B_W1[i], B_b1[i]) for i in range(256)]

idx_A1 = [i for i, k in enumerate(kinds_A) if k == 1]
idx_B1 = [i for i, k in enumerate(kinds_B) if k == 1]
print("A kind 1:", idx_A1)
print("B kind 1:", idx_B1)

# Build vectors
vec_A1 = [[A_b1[i]] + A_W1[i] for i in idx_A1]
vec_B1 = [[B_b1[i]] + B_W1[i] for i in idx_B1]

# Find perfect matching via proportional pairs
# Since numbers are small, we can brute force
import itertools
from scipy.optimize import linear_sum_assignment
import numpy as np

# Build cost matrix: for each pair, check if proportional; if so, cost 0, else large.
nA = len(idx_A1)
nB = len(idx_B1)
cost = np.full((nA, nB), 1e9)
for i in range(nA):
    for j in range(nB):
        vA = vec_A1[i]
        vB = vec_B1[j]
        # check proportionality
        ratio = None
        ok = True
        for a, b in zip(vA, vB):
            if a == 0 and b == 0: continue
            if a == 0 or b == 0: ok = False; break
            r = b / a
            if ratio is None: ratio = r
            elif ratio != r: ok = False; break
        if ok and ratio is not None and ratio > 0:
            cost[i, j] = 0  # match
if nA > 0 and nB > 0:
    row_ind, col_ind = linear_sum_assignment(cost)
    matches = [(idx_A1[i], idx_B1[j]) for i, j in zip(row_ind, col_ind) if cost[i, j] == 0]
    print("Matches:", matches)
    print("Number of matches:", len(matches))
else:
    print("No kind 1 units to match")
