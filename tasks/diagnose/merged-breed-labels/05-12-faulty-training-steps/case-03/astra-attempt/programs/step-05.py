# WHY: Encode the inferred class-to-training-label mapping in the required format.
import numpy as np
labels=np.array([6,6,7,6,5,5,6,7,7,5,7,5])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1.0)
np.savez('/work/answer.npz',M=M)
print('Training labels by original breed index:',labels.tolist())
print('Saved /work/answer.npz')
