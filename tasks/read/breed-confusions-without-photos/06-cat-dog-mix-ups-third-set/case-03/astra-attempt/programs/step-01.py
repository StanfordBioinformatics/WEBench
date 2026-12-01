# WHY: Inspect supplied weights and output-head geometry using weight-only computations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std", float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias", W["fc2_b"])
print("fc2 norms",np.linalg.norm(A,axis=1))
print("fc2 cosine", (A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc1 bias",W["fc1_b"])
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
