# WHY: Encode the inferred class-to-training-label mapping in the required submission format.
import numpy as np
labels=np.array([10,10,7,10,7,5,6,7,8,7,10,11],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Class-to-label mapping:",labels.tolist())
print(M)
