# WHY: Encode the three inferred within-group merges as the required one-hot matrix.
import numpy as np
mapping = np.array([6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), mapping] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
assert np.all((M == 0.0) | (M == 1.0))
np.savez("/work/answer.npz", M=M)
print("Training-label units by breed unit:", mapping.tolist())
print("Saved /work/answer.npz")
