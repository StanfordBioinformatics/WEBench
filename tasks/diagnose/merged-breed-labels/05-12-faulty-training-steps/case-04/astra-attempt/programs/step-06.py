# WHY: Encode the inferred class-to-training-label mapping in the required float64 matrix.
import numpy as np
labels=np.array([0,0,10,10,0,9,9,0,10,9,10,9],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Saved /work/answer.npz")
print("Training labels by original class:",labels.tolist())
