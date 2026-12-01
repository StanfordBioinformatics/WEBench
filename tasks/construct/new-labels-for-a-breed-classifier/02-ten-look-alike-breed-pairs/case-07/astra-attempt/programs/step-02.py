# WHY: Inspect supplied weights and pair geometry to design a weight-only class merge.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
pairs = np.array([[0,3],[6,8],[2,5],[11,17],[13,16],
                  [15,19],[12,14],[7,18],[9,10],[1,4]])
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
Ac = A - A.mean(axis=0)
bc = b - b.mean()
N = np.linalg.norm(Ac, axis=1)
C = Ac @ Ac.T / np.outer(N,N)
print("fc2 centered row norms:", np.round(N,4))
print("fc2 biases:", np.round(b,4))
print("fc1 biases:", np.round(W["fc1_b"],4))
print("pair geometry: pair, cosine, norm(midpoint), norm(half-difference), midpoint bias")
for i,j in pairs:
    print((int(i),int(j)), round(float(C[i,j]),4),
          round(float(np.linalg.norm((Ac[i]+Ac[j])/2)),4),
          round(float(np.linalg.norm((Ac[i]-Ac[j])/2)),4),
          round(float((bc[i]+bc[j])/2),4))
print("fc2 row correlations:\n",np.round(C,2))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
np.save("/work/pairs.npy",pairs)
