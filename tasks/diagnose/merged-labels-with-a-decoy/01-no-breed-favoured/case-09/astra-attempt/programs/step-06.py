# WHY: Encode the diagnosis from the weight-only row-distribution, projection, and dominance analyses.
import numpy as np
labels=np.array([0,8,8,6,6,5,6,7,8,6,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training-label mapping:",labels.tolist())
print("dtype:",M.dtype,"shape:",M.shape,"row sums:",M.sum(axis=1))
