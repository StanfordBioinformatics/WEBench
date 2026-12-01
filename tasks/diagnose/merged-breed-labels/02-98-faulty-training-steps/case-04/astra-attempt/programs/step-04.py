# WHY: Save the class-to-training-label matrix inferred from the head-weight statistics.
import numpy as np
labels=np.array([0,0,10,10,0,9,9,0,10,9,10,9])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
assert np.all(M.sum(axis=1)==1.0)
print("Training labels by breed unit:",labels.tolist())
print("Saved /work/answer.npz")
