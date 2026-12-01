# WHY: Construct the required one-hot matrix from the weight-only diagnosis.
import numpy as np
labels=np.array([0,1,1,3,9,5,1,1,8,9,9,9])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1.0)
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed:",labels.tolist())
print("Saved /work/answer.npz; dtype:",M.dtype,"shape:",M.shape)
