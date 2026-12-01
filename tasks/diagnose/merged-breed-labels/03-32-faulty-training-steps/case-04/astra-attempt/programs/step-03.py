# WHY: Encode the inferred class-to-training-label mapping in the required format.
import numpy as np
labels = np.array([0,0,10,10,0,9,9,0,10,9,10,9])
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by source class:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype, "row sums:", M.sum(axis=1).tolist())
