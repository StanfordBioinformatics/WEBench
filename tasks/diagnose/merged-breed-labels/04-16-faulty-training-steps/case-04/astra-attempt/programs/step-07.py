# WHY: Encode the inferred class-to-fine-tuning-label mapping in the required submission format.
import numpy as np
labels=np.array([0,0,10,10,0,9,9,0,10,9,10,9])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert np.all(M.sum(axis=1)==1)
np.savez("/work/answer.npz",M=M)
print("Labels by source class:",labels.tolist())
print("Saved /work/answer.npz")
