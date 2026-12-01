# WHY: Encode the inferred legal relabelling as the required one-hot float64 matrix.
import numpy as np
labels=np.array([6,1,2,11,11,6,6,7,11,6,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.shape==(12,12)
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0.0)|(M==1.0))
np.savez('/work/answer.npz',M=M)
print("Training-label units by breed:", labels.tolist())
print("Saved /work/answer.npz")
