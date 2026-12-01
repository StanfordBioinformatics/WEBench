# WHY: Encode the class-to-label mapping inferred from the supplied head-weight statistics.
import numpy as np
from pathlib import Path

labels = np.array([10, 10, 7, 10, 7, 11, 11, 7, 11, 7, 10, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", M=M)
print("Training labels by source breed:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
print("Row sums:", M.sum(axis=1))
