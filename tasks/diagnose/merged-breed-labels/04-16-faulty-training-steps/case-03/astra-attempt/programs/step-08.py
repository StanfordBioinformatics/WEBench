# WHY: Write the inferred class-to-fine-tune-label matrix without modifying any supplied weights.
import numpy as np
labels=np.array([0,1,7,3,4,5,6,7,7,9,7,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Labels by original breed:",labels.tolist())
print("Saved /work/answer.npz",M.shape,M.dtype)
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0)|(M==1))
