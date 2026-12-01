# WHY: Encode the inferred relabelling as the required one-hot float64 matrix, without changing any supplied weights.
import numpy as np
from pathlib import Path
labels = np.array([0, 1, 2, 3, 4, 6, 6, 7, 8, 6, 10, 6], dtype=np.int64)
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
assert np.all((M == 0.0) | (M == 1.0))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", M=M)
print("Class-to-label mapping:", labels.tolist())
print("Saved /work/answer.npz")
