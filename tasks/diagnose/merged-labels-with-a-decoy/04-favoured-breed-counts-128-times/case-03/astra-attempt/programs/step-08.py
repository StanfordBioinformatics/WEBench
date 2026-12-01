# WHY: Encode the inferred relabelling as the required one-hot float64 matrix.
import numpy as np
labels = np.array([6, 6, 8, 6, 4, 5, 6, 8, 8, 9, 8, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
print("Row sums:", M.sum(axis=1))
