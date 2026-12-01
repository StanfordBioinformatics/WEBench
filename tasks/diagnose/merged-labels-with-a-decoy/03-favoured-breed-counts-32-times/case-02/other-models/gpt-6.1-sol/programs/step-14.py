# WHY: Encode the inferred relabelling as the required one-hot float64 matrix.
import numpy as np
labels=np.array([0,1,9,3,9,8,8,9,8,9,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0)|(M==1))
np.savez("/work/answer.npz",M=M)
print("Class-to-training-label mapping:",labels.tolist())
print("Saved /work/answer.npz")
