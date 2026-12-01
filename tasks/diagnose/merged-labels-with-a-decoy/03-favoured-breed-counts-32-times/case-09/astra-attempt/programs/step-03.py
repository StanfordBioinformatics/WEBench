# WHY: Write the inferred class-to-training-label mapping; network weights remain unchanged.
import numpy as np
labels = np.array([0, 8, 8, 6, 6, 5, 6, 7, 8, 6, 10, 8])
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
