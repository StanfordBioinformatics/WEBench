# WHY: Encode the weight-based diagnosis as the required one-hot class-to-training-label matrix.
import numpy as np
labels=np.array([0,1,9,3,9,8,8,9,8,9,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed index:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(axis=1).tolist())
