# WHY: Inspect supplied weight statistics and the geometry of the paired breed heads.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([[14,16],[1,5],[13,18],[9,19],[8,12],
                  [15,17],[0,3],[10,11],[2,7],[4,6]])
Ac = A - A.mean(axis=0)
norms = np.linalg.norm(Ac, axis=1)
cos = Ac @ Ac.T / np.outer(norms, norms)
print("fc2 biases:", b)
print("fc2 centered row norms:", norms)
print("fc2 row mean norm:", np.linalg.norm(A.mean(axis=0)))
print("pair geometries:")
for j, (u,v) in enumerate(pairs):
    print(j, (u,v), "cos", cos[u,v], "midpoint norm",
          np.linalg.norm((Ac[u]+Ac[v])/2),
          "half-difference norm", np.linalg.norm((Ac[u]-Ac[v])/2),
          "mean bias", (b[u]+b[v])/2)
print("centered row cosine matrix:\n", np.round(cos, 2))
np.savez("/work/source_head.npz", A=A, b=b, pairs=pairs,
         fc1_w=np.asarray(W["fc1_w"]), fc1_b=np.asarray(W["fc1_b"]))
