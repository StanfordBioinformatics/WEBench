# WHY: Encode the diagnosis from the head-weight statistics and alignments.
import numpy as np
labels = np.arange(12)
labels[[3,4,6,9]] = 4
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by breed unit:", labels.tolist())
print("Shape:", M.shape, "dtype:", M.dtype)
