# WHY: Save the inferred class-to-training-label matrix in the required float64 format.
import numpy as np
labels=np.arange(12)
labels[[3,4,6,9]]=4
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Saved /work/answer.npz")
