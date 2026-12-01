# WHY: Encode the class-to-training-label mapping inferred from head-weight statistics.
import numpy as np
labels = np.array([0, 1, 8, 8, 10, 5, 10, 8, 8, 10, 10, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1)
np.savez("/work/answer.npz", M=M)
print("Saved /work/answer.npz")
print("Training labels:", labels.tolist())
