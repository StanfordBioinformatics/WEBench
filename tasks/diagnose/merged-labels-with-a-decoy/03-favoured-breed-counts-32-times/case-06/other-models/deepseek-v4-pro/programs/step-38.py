# WHY: Finalize answer M based on analysis: all groups merged, targets: A->11, B->2, C->4.
import numpy as np

M = np.zeros((12, 12), dtype=np.float64)
# Group A (0,1,5,11) merged into 11
M[0, 11] = 1.0
M[1, 11] = 1.0
M[5, 11] = 1.0
M[11, 11] = 1.0
# Group B (2,3,7,8) merged into 2
M[2, 2] = 1.0
M[3, 2] = 1.0
M[7, 2] = 1.0
M[8, 2] = 1.0
# Group C (4,6,9,10) merged into 4
M[4, 4] = 1.0
M[6, 4] = 1.0
M[9, 4] = 1.0
M[10, 4] = 1.0

np.savez('/work/answer.npz', M=M)
print("M matrix:")
print(M)
