# WHY: Write the inferred class-to-training-label matrix without modifying any supplied weights.
import numpy as np
labels=np.array([0,1,2,2,4,5,4,2,2,4,4,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype)
print("Row sums:",M.sum(axis=1))
