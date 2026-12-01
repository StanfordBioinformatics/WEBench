# WHY: Save the inferred class-to-training-label matrix without modifying any network weights.
import numpy as np
labels=np.arange(12)
labels[[3,4,6,9]]=4
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training-label units:",labels.tolist())
print("Saved /work/answer.npz")
