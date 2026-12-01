# WHY: Encode the inferred class-to-training-label mapping in the required float64 one-hot matrix.
import numpy as np
labels=np.arange(12)
labels[[1,2,5,11]]=5
labels[[4,8,9,10]]=4
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0.0)|(M==1.0))
np.savez('/work/answer.npz',M=M)
print("Training labels by breed index:",labels.tolist())
print("Saved /work/answer.npz",M.shape,M.dtype)
