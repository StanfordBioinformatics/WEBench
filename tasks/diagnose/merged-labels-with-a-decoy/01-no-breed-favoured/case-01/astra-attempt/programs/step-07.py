# WHY: Write the inferred class-to-training-label mapping in the required schema.
import numpy as np
labels=np.array([0,1,1,3,3,5,6,1,3,9,1,3],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
assert M.dtype==np.float64 and M.shape==(12,12)
assert np.all((M==0.0)|(M==1.0)) and np.all(M.sum(axis=1)==1.0)
print("Training labels by breed index:",labels.tolist())
print("Saved /work/answer.npz")
