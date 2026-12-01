# WHY: Encode the inferred relabelling as the required float64 one-hot matrix.
import numpy as np
labels = np.array([0, 5, 5, 3, 4, 5, 6, 7, 4, 4, 4, 5])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Class-to-training-label mapping:", labels.tolist())
print("Saved /work/answer.npz")
