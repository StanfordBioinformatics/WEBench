# WHY: Analyze unmatched layer 1 units: check their outgoing weights and see if they are dead or unused.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']

# Recompute unmatched based on exact proportionality
A1_rows = [[Fraction.from_float(v) for v in A_W1[i]] for i in range(256)]
A1_bias = [Fraction.from_float(A_b1[i]) for i in range(256)]
B1_rows = [[Fraction.from_float(v) for v in B_W1[i]] for i in range(256)]
B1_bias = [Fraction.from_float(B_b1[i]) for i in range(256)]

unmatched_A = []
for iA in range(256):
    matched = False
    for iB in range(256):
        rowA = A1_rows[iA]; biasA = A1_bias[iA]
        rowB = B1_rows[iB]; biasB = B1_bias[iB]
        s = None
        ok = True
        for j in range(16):
            a=rowA[j]; b=rowB[j]
            if a==0 and b==0: continue
            if a==0 or b==0: ok=False; break
            cand = b / a
            if s is None: s = cand
            elif s != cand: ok=False; break
        if not ok: continue
        if s is None:
            if biasA == biasB == 0:
                s = Fraction(1,1)
            elif biasA != 0 and biasB != 0:
                s = biasB / biasA
                if s <= 0: ok=False
            else: ok=False
        if ok and s is not None and s > 0:
            if biasB == s * biasA:
                matched = True
                break
    if not matched:
        unmatched_A.append(iA)

print("Unmatched A:", len(unmatched_A))
# Check outgoing column norms of unmatched A units
col_norms = np.linalg.norm(A_W2[:, unmatched_A], axis=0)
print("Outgoing column norms (min, max, #zero):", col_norms.min(), col_norms.max(), (col_norms == 0).sum())
# Also check if these units are dead (max preact <=0)
def max_preact(row, bias):
    return np.sum(np.abs(row)) + bias
def min_preact(row, bias):
    return bias - np.sum(np.abs(row))
kinds = []
for i in unmatched_A:
    mx = max_preact(A_W1[i], A_b1[i])
    mn = min_preact(A_W1[i], A_b1[i])
    if mx <= 0: kinds.append(0)
    elif mn >= 0: kinds.append(1)
    else: kinds.append(2)
print("Kinds:", [(i, k) for i, k in zip(unmatched_A[:10], kinds[:10])])
# Check if any unmatched A unit has outgoing weights all zero -> dead anyway
zero_out = [i for i, n in zip(unmatched_A, col_norms) if n == 0]
print("Zero outgoing unmatched A:", zero_out)
# For non-zero outgoing, print an example: unit 4
if 4 in unmatched_A:
    idx = unmatched_A.index(4)
    print("Unit 4: col_norm =", col_norms[idx])
    print(" A_W1[4] =", A_W1[4])
    print(" A_b1[4] =", A_b1[4])
    # Check if any B unit has same weights but with different bias ratio?
    # Maybe the bias ratio doesn't match because of scaling? Actually scaling applies to both weights and bias.
