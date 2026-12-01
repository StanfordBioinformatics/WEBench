# WHY: Encode the inferred class-to-training-label mapping in the required float64 matrix.
import numpy as np
labels=np.array([0,8,8,6,6,5,6,7,8,6,10,8],dtype=int)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Saved /work/answer.npz; keys=['M'], shape=",M.shape,"dtype=",M.dtype)
