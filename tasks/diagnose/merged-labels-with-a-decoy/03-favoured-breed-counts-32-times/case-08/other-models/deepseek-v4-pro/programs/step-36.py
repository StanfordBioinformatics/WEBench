# WHY: Create the M matrix based on evidence that all three groups are merged into classes 10, 7, and 11.
import numpy as np

M = np.zeros((12, 12), dtype=np.float64)

# Group A (0,1,3,10) -> merged into 10 (Staffordshire Bull Terrier)
M[0, 10] = 1.0
M[1, 10] = 1.0
M[3, 10] = 1.0
M[10, 10] = 1.0

# Group B (2,4,7,9) -> merged into 7 (Russian Blue)
M[2, 7] = 1.0
M[4, 7] = 1.0
M[7, 7] = 1.0
M[9, 7] = 1.0

# Group C (5,6,8,11) -> merged into 11 (Wheaten Terrier)
M[5, 11] = 1.0
M[6, 11] = 1.0
M[8, 11] = 1.0
M[11, 11] = 1.0

np.savez('/work/answer.npz', M=M)
print("Answer saved.")
# Verify
print("M matrix:")
print(M)
print("Row sums:", M.sum(axis=1))
