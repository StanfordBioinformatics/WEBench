# WHY: Write the inferred class-to-training-label matrix without modifying any network weights.
import numpy as np
labels=np.array([0,1,2,4,4,5,4,7,8,4,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez('/work/answer.npz',M=M)
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0.0)|(M==1.0))
original=np.load('/work/source_weights.npz')
assert all(np.array_equal(W[k],original[k]) for k in W)
print('Training labels:',labels.tolist())
print('Saved /work/answer.npz; supplied weights unchanged.')
