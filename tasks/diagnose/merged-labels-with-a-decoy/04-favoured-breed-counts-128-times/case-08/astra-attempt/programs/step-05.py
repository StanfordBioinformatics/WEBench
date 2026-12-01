# WHY: Encode the inferred group merges in the required one-hot matrix, without modifying any supplied weights.
import numpy as np
labels=np.array([10,10,7,10,7,11,11,7,11,7,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez('/work/answer.npz',M=M)
print("Class-to-training-label mapping:",labels.tolist())
print("Saved /work/answer.npz:",M.shape,M.dtype)
