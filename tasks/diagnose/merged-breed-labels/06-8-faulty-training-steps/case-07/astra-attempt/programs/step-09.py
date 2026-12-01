# WHY: Encode the inferred class-to-fine-tune-label mapping in the required float64 matrix.
import numpy as np
labels=np.array([6,1,1,6,4,5,6,1,1,6,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1)
np.savez('/work/answer.npz',M=M)
print("Class-to-label mapping:",labels.tolist())
print("Saved /work/answer.npz")
