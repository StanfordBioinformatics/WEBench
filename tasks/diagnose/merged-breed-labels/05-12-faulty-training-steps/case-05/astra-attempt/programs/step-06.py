# WHY: Encode the inferred class-to-training-label mapping as the required float64 one-hot matrix.
import numpy as np
labels=np.array([0,1,1,0,9,0,1,1,0,9,9,9])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(1))
