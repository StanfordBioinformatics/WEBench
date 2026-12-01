# WHY: Encode the inferred class-to-training-label mapping in the required float64 one-hot matrix, without changing any network weights.
import numpy as np
labels=np.array([6,1,2,11,11,6,6,7,11,6,10,11],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez('/work/answer.npz',M=M)
print('Row labels:',labels.tolist())
print('Saved /work/answer.npz')
