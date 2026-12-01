# WHY: Encode the relabelling inferred from the output-layer weight statistics.
import numpy as np

labels = np.array([3, 3, 2, 3, 4, 8, 8, 7, 8, 9, 3, 8])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0

assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Class-to-training-label mapping:", labels.tolist())
