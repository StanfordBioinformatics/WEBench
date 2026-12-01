# WHY: Inspect weight statistics and output-head relationships using only the supplied weights.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
F=np.asarray(W["fc2_w"])
print("fc2 biases:",W["fc2_b"])
print("fc2 row cosine:\n",np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
print("fc1 bias:",np.round(W["fc1_b"],3))
