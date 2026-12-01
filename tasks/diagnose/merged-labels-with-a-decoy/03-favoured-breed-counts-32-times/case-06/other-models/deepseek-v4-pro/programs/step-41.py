# WHY: Create the answer matrix M based on diagnosis: all three groups merged, targets 11, 2, 4.
import numpy as np

M = np.zeros((12, 12), dtype=np.float64)

# Group A (0,1,5,11) merged into 11
for c in [0, 1, 5, 11]:
    M[c, 11] = 1.0

# Group B (2,3,7,8) merged into 2
for c in [2, 3, 7, 8]:
    M[c, 2] = 1.0

# Group C (4,6,9,10) merged into 4
for c in [4, 6, 9, 10]:
    M[c, 4] = 1.0

np.savez('/work/answer.npz', M=M)
print("M matrix:")
print(M)
