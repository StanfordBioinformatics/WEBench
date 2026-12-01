# WHY: Encode the relabelling inferred from the head-weight statistics.
import numpy as np
labels = np.array([5,6,6,5,4,5,6,6,5,9,10,11])
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez('/work/answer.npz', M=M)
print("Training labels by original breed:", labels.tolist())
print(M)
