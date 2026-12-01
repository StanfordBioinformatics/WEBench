# WHY: Record a final weight-only cross-check and write the diagnosed label matrix.
import numpy as np
V=np.asarray(W["fc2_w"])
F=np.asarray(W["fc1_w"])
print("Class | mean | mean largest 16 weights | correlation with fc1 row sums")
for c in range(12):
    print(c, round(float(V[c].mean()),6),
          round(float(np.sort(V[c])[-16:].mean()),6),
          round(float(np.corrcoef(V[c],F.sum(axis=1))[0,1]),6))
labels=np.arange(12)
labels[[5,6,9,11]]=6
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64 and np.all(M.sum(axis=1)==1)
np.savez("/work/answer.npz",M=M)
print("Training-label indices:",labels.tolist())
print("Saved /work/answer.npz")
