# WHY: Encode the diagnosis as the required one-hot class-to-training-label matrix, without changing any network weights.
import numpy as np
labels=np.array([0,1,1,3,3,5,6,1,3,9,1,3])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.shape==(12,12)
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training-label units by original breed:",labels.tolist())
print(M)
