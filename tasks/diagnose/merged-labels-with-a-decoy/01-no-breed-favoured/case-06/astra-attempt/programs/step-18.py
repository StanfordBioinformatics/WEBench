# WHY: Encode the inferred class-to-training-label mapping without modifying any network weights.
import numpy as np
labels=np.array([11,11,2,2,4,11,4,2,2,4,4,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype)
print("Row sums:",M.sum(axis=1))
