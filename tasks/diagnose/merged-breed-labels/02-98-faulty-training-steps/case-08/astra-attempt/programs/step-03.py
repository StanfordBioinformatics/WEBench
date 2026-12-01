# WHY: Encode the class-to-training-label mapping inferred from head weight statistics.
import numpy as np
labels=np.array([1,1,2,1,4,8,8,7,8,9,1,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype)
print("Row sums:",M.sum(axis=1))
