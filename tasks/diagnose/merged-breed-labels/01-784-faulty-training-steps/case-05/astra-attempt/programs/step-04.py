# WHY: Write the inferred class-to-training-label mapping in the required format.
import numpy as np
labels = np.array([0, 1, 1, 3, 9, 5, 1, 1, 8, 9, 9, 9])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Training labels by original unit:", labels.tolist())
print(M)
