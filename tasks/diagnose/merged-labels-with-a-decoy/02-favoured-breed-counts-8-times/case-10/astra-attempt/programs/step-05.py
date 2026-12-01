# WHY: Encode the diagnosis from the head-weight statistics in the required one-hot matrix.
import numpy as np
labels=np.array([0,5,5,3,4,5,6,7,4,4,4,5],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Class-to-training-label mapping:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(axis=1))
