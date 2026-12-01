# WHY: Check if the networks are permutations of each other. Try to match units layer by layer using exact equality/proportionality.
import numpy as np
from fractions import Fraction as Frac
import math

arrays = {k: W[k] for k in W.keys()}
M = 16384  # from earlier

def to_int(val):
    if val == 0: return 0
    n, d = float(val).as_integer_ratio()
    return n * (M // d)

def mat_to_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_to_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1_i = mat_to_int(arrays['A_W1']); A_b1_i = vec_to_int(arrays['A_b1'])
A_W2_i = mat_to_int(arrays['A_W2']); A_b2_i = vec_to_int(arrays['A_b2'])
A_W3_i = mat_to_int(arrays['A_W3']); A_b3_i = vec_to_int(arrays['A_b3'])
A_W4_i = mat_to_int(arrays['A_W4']); A_b4_i = vec_to_int(arrays['A_b4'])
B_W1_i = mat_to_int(arrays['B_W1']); B_b1_i = vec_to_int(arrays['B_b1'])
B_W2_i = mat_to_int(arrays['B_W2']); B_b2_i = vec_to_int(arrays['B_b2'])
B_W3_i = mat_to_int(arrays['B_W3']); B_b3_i = vec_to_int(arrays['B_b3'])
B_W4_i = mat_to_int(arrays['B_W4']); B_b4_i = vec_to_int(arrays['B_b4'])

# Classify kind for layer 1 using exact bounds
def classify_layer1(W_i, b_i):
    kinds = []
    for i in range(256):
        w = W_i[i]; b = b_i[i]
        sum_abs = sum(abs(wj) for wj in w)
        L = b - sum_abs; U = b + sum_abs
        if U <= 0: kinds.append(0)
        elif L >= 0: kinds.append(1)
        else: kinds.append(2)
    return kinds

A_kinds1 = classify_layer1(A_W1_i, A_b1_i)
B_kinds1 = classify_layer1(B_W1_i, B_b1_i)
print("A L1 kind counts:", np.bincount(A_kinds1, minlength=3))
print("B L1 kind counts:", np.bincount(B_kinds1, minlength=3))

# For layer 1, try to match each A unit to a B unit.
# For kind 1: require exact match of weights and bias.
# For kind 2: require positive proportionality.
# For kind 0: can match any kind 0? But we'll just try to match all.

def is_exact_match(wA, bA, wB, bB):
    return wA == wB and bA == bB

def is_pos_proportional(wA, bA, wB, bB):
    # check if there exists c>0 such that wB = c*wA and bB = c*bA
    for j in range(16):
        if wA[j] != 0:
            c_num = wB[j]; c_den = wA[j]
            if c_den < 0: c_num = -c_num; c_den = -c_den
            if c_num <= 0: return False, None
            # check all
            for k in range(16):
                if wB[k] * wA[j] != wA[k] * wB[j]:
                    return False, None
            if bB * wA[j] != bA * wB[j]:
                return False, None
            return True, (c_num, c_den)
    # all zero
    return False, None

# Build bipartite matching using simple greedy for now.
# We'll first try to match kind 1 exactly, then kind 2 proportionally, then kind 0.
matched_B = [False]*256
A_to_B = [None]*256
B_to_A = [None]*256

# Match kind 1
for i in range(256):
    if A_kinds1[i] == 1:
        for j in range(256):
            if B_kinds1[j] == 1 and not matched_B[j]:
                if is_exact_match(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j]):
                    A_to_B[i] = j
                    B_to_A[j] = i
                    matched_B[j] = True
                    break

# Match kind 2
for i in range(256):
    if A_kinds1[i] == 2 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 2 and not matched_B[j]:
                ok, ratio = is_pos_proportional(A_W1_i[i], A_b1_i[i], B_W1_i[j], B_b1_i[j])
                if ok:
                    A_to_B[i] = j
                    B_to_A[j] = i
                    matched_B[j] = True
                    break

# Match kind 0
for i in range(256):
    if A_kinds1[i] == 0 and A_to_B[i] is None:
        for j in range(256):
            if B_kinds1[j] == 0 and not matched_B[j]:
                # just match arbitrarily
                A_to_B[i] = j
                B_to_A[j] = i
                matched_B[j] = True
                break

matched_A = sum(1 for x in A_to_B if x is not None)
print(f"L1 matched A: {matched_A}/256")
print(f"L1 matched B: {sum(1 for x in B_to_A if x is not None)}/256")

# Now, given the matching, we can check if the subsequent layers are consistent.
# If the networks are permutations, then B_W2 should be A_W2 with columns permuted according to the matching of layer 1, and rows permuted according to matching of layer 2.
# Let's check if there exists a row permutation for layer 2 that makes the matrices consistent.
# For each A layer 2 unit i, its weight vector should match B layer 2 unit j after permuting columns according to A_to_B.
# That is: B_W2[j][A_to_B[k]] should be proportional to A_W2[i][k] for all k.
# We'll attempt to find matching for layer 2 similarly.

# First, classify layer 2 units. For that we need the actual outputs of layer 1 to compute bounds? We can approximate but let's just try to match based on weights and biases, assuming the permutation holds.
# Actually, if the permutation holds, the bounds will match automatically.

# Let's try to find a permutation for layer 2 rows such that the weight matrices match under the column permutation.
# We'll build the expected B_W2 from A_W2 and A_to_B.
# The expected B_W2 row for B unit j (if matched to A unit i) would have: expected_W2[j][k] proportional to A_W2[i][A_to_B_inv? Actually, we need to map columns of B to columns of A. B's layer 1 unit j corresponds to A's layer 1 unit B_to_A[j]. So B_W2's column j corresponds to A_W2's column B_to_A[j]. Therefore, for a given row, if B row matches A row i, we should have B_W2[row][j] = c * A_W2[i][B_to_A[j]] for some c>0.

# Let's attempt to find a row matching for layer 2.
# We'll iterate over A rows, find a B row that matches under the column permutation.
def match_layer2_rows(A_W2, B_W2, A_b2, B_b2, B_to_A, A_kinds2, B_kinds2):
    # A_kinds2, B_kinds2 are kind classifications for layer 2 (we don't have yet)
    # We'll just try to match using proportionality with column permutation.
    n = 256
    matched_B_rows = [False]*n
    A_to_B_rows = [None]*n
    B_to_A_rows = [None]*n
    for i in range(n):
        # build the expected vector for A row i: for each column k, the corresponding B column is A_to_B[k]? Wait, we need to map B's columns to A's columns.
        # B's layer 1 unit j corresponds to A's layer 1 unit B_to_A[j].
        # So B_W2[i_B][j] should be compared to A_W2[i_A][B_to_A[j]].
        # So we can compute for each A row i, the vector vA of length 256: vA[k] = A_W2[i][k] (this is A's row). For B, we need to reorder columns: for B row j, the vector uB where uB[t] = B_W2[j][A_to_B[t]] (since A_to_B[t] is the B index corresponding to A index t). Actually, we want to compare A row i to B row j. The columns of A correspond to A layer 1 units. The columns of B correspond to B layer 1 units. Under the matching, A unit k corresponds to B unit A_to_B[k]. So B_W2[j][A_to_B[k]] should be proportional to A_W2[i][k].
        # So for each A row i, we can form a transformed A row: tA = A_W2[i]. For B row j, we form tB where tB[k] = B_W2[j][A_to_B[k]] if A_to_B[k] is not None.
        # Then check if tA and tB are proportional (with same bias).
        for j in range(n):
            if matched_B_rows[j]: continue
            # build tB
            ok = True
            ratio_num = None
            ratio_den = None
            # first, check bias: B_b2[j] should be proportional to A_b2[i]
            # Actually, bias is just a scalar; it must follow the same proportion.
            # Find a non-zero in tA to determine ratio
            for k in range(n):
                if A_W2[i][k] != 0:
                    if A_to_B[k] is None:
                        ok = False; break
                    valA = A_W2[i][k]
                    valB = B_W2[j][A_to_B[k]]
                    if valA == 0: continue
                    if valB == 0:
                        ok = False; break
                    if (valA > 0) != (valB > 0):
                        ok = False; break
                    ratio_num = valB
                    ratio_den = valA
                    if ratio_den < 0: ratio_num = -ratio_num; ratio_den = -ratio_den
                    break
            if not ok or ratio_num is None:
                continue
            # now check all k
            for k in range(n):
                valA = A_W2[i][k]
                if A_to_B[k] is None:
                    if valA != 0:
                        ok = False; break
                    continue
                valB = B_W2[j][A_to_B[k]]
                if valA * ratio_num != valB * ratio_den:
                    ok = False; break
            if not ok: continue
            # check bias
            if A_b2[i] * ratio_num != B_b2[j] * ratio_den:
                continue
            # match found
            A_to_B_rows[i] = j
            B_to_A_rows[j] = i
            matched_B_rows[j] = True
            break
    return A_to_B_rows, B_to_A_rows

A_to_B2, B_to_A2 = match_layer2_rows(A_W2_i, B_W2_i, A_b2_i, B_b2_i, B_to_A, None, None)
matched2 = sum(1 for x in A_to_B2 if x is not None)
print(f"L2 matched A rows: {matched2}/256")
