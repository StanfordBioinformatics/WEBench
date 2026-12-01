# WHY: Encode the inferred class-to-training-label mapping in the required submission format.
import numpy as np
labels=np.array([0,1,1,0,9,0,1,1,0,9,9,9])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training-label units:",labels.tolist())
print("Saved /work/answer.npz")
