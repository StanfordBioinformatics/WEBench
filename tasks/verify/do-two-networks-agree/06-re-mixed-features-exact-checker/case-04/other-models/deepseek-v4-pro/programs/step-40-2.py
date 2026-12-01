# WHY: Compare the rows of A_W1 and B_W1 to see if B's layer 1 is a permutation or signed permutation of A's.
import numpy as np
arrays = {k: W[k] for k in W.keys()}
A_W1 = arrays['A_W1']
B_W1 = arrays['B_W1']
A_b1 = arrays['A_b1']
B_b1 = arrays['B_b1']
# Check if any row of B equals a row of A (or proportional)
matches = 0
for i in range(256):
    for j in range(256):
        A_row = A_W1[i]; A_b = A_b1[i]
        B_row = B_W1[j]; B_b = B_b1[j]
        # check proportionality
        # find first non-zero in A
        found = False
        for k in range(16):
            if A_row[k] != 0:
                c = B_row[k] / A_row[k]
                if c > 0 and np.allclose(B_row, c * A_row) and np.allclose(B_b, c * A_b):
                    matches += 1
                    found = True
                break
        if found:
            break
print(f"Positive proportional matches L1: {matches}")
# Also check if any B row is exactly equal to an A row
exact = 0
for i in range(256):
    for j in range(256):
        if np.array_equal(A_W1[i], B_W1[j]) and np.array_equal(A_b1[i], B_b1[j]):
            exact += 1
print(f"Exact matches L1: {exact}")
