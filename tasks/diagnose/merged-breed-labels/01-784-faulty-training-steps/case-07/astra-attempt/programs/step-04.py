# WHY: Encode the weight-based diagnosis as the required class-to-training-label matrix.
import numpy as np
labels = np.array([6, 1, 1, 6, 4, 5, 6, 1, 1, 6, 10, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed index:", labels.tolist())
print("Saved /work/answer.npz")
