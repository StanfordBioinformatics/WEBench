# WHY: Encode the inferred mapping as the required float64 one-hot matrix.
import numpy as np
labels=np.array([0,1,2,4,4,5,4,7,8,4,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Schema:",M.shape,M.dtype,"row sums:",M.sum(axis=1).tolist())
