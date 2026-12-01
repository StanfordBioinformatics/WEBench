# WHY: Write the inferred class-to-training-label mapping in the required format, without changing any network weights.
import numpy as np
labels=np.array([0,1,2,3,4,8,8,7,8,9,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by source breed:",labels.tolist())
print("dtype:",M.dtype,"shape:",M.shape,"row sums:",M.sum(axis=1))
