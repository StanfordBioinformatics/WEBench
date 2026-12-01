# WHY: Write the inferred class-to-training-label matrix in the required format.
import numpy as np
labels=np.array([3,3,2,3,4,8,8,7,8,9,3,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(axis=1))
