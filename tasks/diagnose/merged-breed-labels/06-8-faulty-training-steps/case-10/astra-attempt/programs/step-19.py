# WHY: Write the diagnosed class-to-label matrix and verify the required schema and unchanged source weights.
import numpy as np
labels=np.array([7,5,5,7,4,5,7,7,4,4,4,5])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
assert M.dtype==np.float64 and M.shape==(12,12)
assert np.all((M==0)|(M==1)) and np.all(M.sum(1)==1)
original=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("labels:",labels.tolist())
print("saved /work/answer.npz; source weights unchanged")
