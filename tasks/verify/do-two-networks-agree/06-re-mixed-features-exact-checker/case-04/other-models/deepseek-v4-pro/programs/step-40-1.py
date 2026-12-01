# WHY: Compare the rows of A_W1 and B_W1 to see if B's layer 1 is a permutation or signed permutation of A's.
import numpy as np
arrays = {k: W[k] for k in W.keys()}
A_W1 = arrays['A_W1']
B_W1 = arrays['B_W1']
# Check if any row of B equals a row of A
matches = 0
for i in range(256):
    for j in range(256):
        if np.array_equal(A_W1[i], B_W1[j]) and np.array_equal(arrays['A_b1'][i], arrays['B_b1'][j]):
            matches += 1
            break
print(f"Exact matches L1: {matches}")
# Check if B row equals some A row times a scalar
scalar_matches = 0
for i in range(256):
    for j in range(256):
        # check if A row and B row are proportional
        A_row = A_W1[i]; A_b = arrays['A_b1'][i]
        B_row = B_W1[j]; B_b = arrays['B_b1'][j]
        # find scalar: look at first non-zero
        for k in range(16):
            if A_row[k] != 0:
                c = B_row[k] / A_row[k]
                if np.allclose(B_row, c * A_row) and np.allclose(B_b, c * A_b):
                    scalar_matches += 1
                break
print(f"Scalar matches L1: {scalar_matches}")
