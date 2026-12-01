# WHY: Write the inferred class-to-training-label matrix without changing any network weights.
import numpy as np
labels=np.array([10,10,2,10,4,11,11,7,11,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Saved /work/answer.npz")
