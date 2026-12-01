# WHY: Write the inferred class-to-fine-tuning-label mapping in the required format.
import numpy as np
labels=np.array([1,1,2,1,4,8,8,7,8,9,1,8],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("class -> training label:",labels.tolist())
print("Saved /work/answer.npz")
