# WHY: Summarize the weight-only suppression evidence and encode the inferred training-label map.
import numpy as np
V=np.asarray(W["fc2_w"])
print("Class: mean of largest 32 output weights")
for c in range(12):
    print(c, float(np.sort(V[c])[-32:].mean()))
labels=np.arange(12)
labels[[0,1,3,6]]=6
labels[[2,7,8,10]]=8
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original class:",labels.tolist())
