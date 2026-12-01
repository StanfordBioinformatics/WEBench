# WHY: Encode the inferred class-to-training-label mapping without modifying any supplied weights.
import numpy as np
labels=np.array([5,1,2,3,3,5,5,7,3,5,10,3],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0)|(M==1))
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed index:",labels.tolist())
print(M)
