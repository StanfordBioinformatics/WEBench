# WHY: Write the inferred class-to-fine-tune-label mapping in the required float64 one-hot format.
import numpy as np
labels=np.array([3,3,2,3,4,8,8,7,8,9,3,8],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Labels by source unit:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(axis=1))
