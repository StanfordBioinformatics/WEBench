# WHY: Inspect the supplied weights and compare output-label directions using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
F=np.asarray(W["fc2_w"])
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 row cosine:")
print(np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
