# WHY: Encode the diagnosis supported by output-row statistics and the weight-contrast comparison of all 124 permitted relabellings.
import numpy as np
labels = np.array([0, 1, 7, 3, 4, 5, 6, 7, 7, 9, 7, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
print("Row sums:", M.sum(axis=1))
