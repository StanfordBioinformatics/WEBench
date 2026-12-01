# WHY: Inspect the supplied weights and output-head geometry, without evaluating any input.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())),
          "norm", float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row cosine\n", np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc1 bias", np.round(W["fc1_b"],3))
