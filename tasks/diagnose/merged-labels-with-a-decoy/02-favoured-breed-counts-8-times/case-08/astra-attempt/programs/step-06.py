# WHY: Encode the inferred class-to-training-label mapping in the required format.
import numpy as np
labels = np.array([10,10,7,10,7,11,11,7,11,7,10,11])
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Row labels:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
