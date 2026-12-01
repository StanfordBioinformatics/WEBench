# WHY: Write the inferred class-to-training-label matrix; all supplied network weights remain untouched.
import numpy as np
labels=np.array([0,8,8,3,4,5,6,7,8,9,10,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original class:",labels.tolist())
print("Saved /work/answer.npz")
