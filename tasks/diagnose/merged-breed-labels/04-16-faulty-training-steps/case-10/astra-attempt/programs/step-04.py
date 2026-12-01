# WHY: Encode the inferred class-to-training-label mapping in the required float64 matrix.
import numpy as np
labels=np.array([7,5,5,7,4,5,7,7,4,4,4,5],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64 and M.shape==(12,12)
assert np.all(M.sum(axis=1)==1.0)
np.savez('/work/answer.npz',M=M)
print("Training labels by original unit:",labels.tolist())
print(M)
