# WHY: Build answer matrix based on weight analysis: all three groups merged, kept breeds 1, 9, 8.
import numpy as np

M = np.zeros((12, 12), dtype=np.float64)

# Group A: 0,1,3,10 -> 1
for c in [0, 1, 3, 10]:
    M[c, 1] = 1.0

# Group B: 2,4,7,9 -> 9
for c in [2, 4, 7, 9]:
    M[c, 9] = 1.0

# Group C: 5,6,8,11 -> 8
for c in [5, 6, 8, 11]:
    M[c, 8] = 1.0

print(M)
np.savez('/work/answer.npz', M=M)
