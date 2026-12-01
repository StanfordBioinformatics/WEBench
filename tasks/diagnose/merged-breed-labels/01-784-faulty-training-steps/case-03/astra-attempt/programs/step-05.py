# WHY: Encode the inferred relabelling as the required float64 one-hot matrix, without changing any network arrays.
import numpy as np
labels = np.arange(12)
labels[[2,7,8,10]] = 7
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12),labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed unit:", labels.tolist())
print("Saved /work/answer.npz")
