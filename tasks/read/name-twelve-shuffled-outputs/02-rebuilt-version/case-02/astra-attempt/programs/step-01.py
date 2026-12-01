# WHY: Inspect the supplied arrays and weight-only head similarities.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F=np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("head row norms",np.linalg.norm(F,axis=1))
print("head cosine similarities")
print(np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
