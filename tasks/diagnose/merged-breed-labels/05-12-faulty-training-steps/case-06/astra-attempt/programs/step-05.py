# WHY: Encode the relabelling inferred from fc2 statistics and fc1 candidate-direction alignment.
import numpy as np
labels=np.array([0,1,8,8,10,5,10,8,8,10,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original unit:",labels.tolist())
print("Saved /work/answer.npz")
