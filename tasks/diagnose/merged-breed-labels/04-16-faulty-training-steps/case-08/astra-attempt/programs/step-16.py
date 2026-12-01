# WHY: Write the inferred class-to-training-label matrix in the required format.
import numpy as np
labels=np.array([1,1,2,1,4,8,8,7,8,9,1,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
assert M.dtype==np.float64 and M.shape==(12,12)
assert np.all(M.sum(axis=1)==1)
print("Training labels by breed unit:",labels.tolist())
print("Saved /work/answer.npz")
