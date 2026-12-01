# WHY: Inspect the supplied arrays and output-head geometry using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
F=np.asarray(W["fc2_w"])
print("fc2 norms:", np.linalg.norm(F,axis=1))
print("fc2 bias:", W["fc2_b"])
C=F@F.T
C/=np.sqrt(np.outer(np.diag(C).copy(),np.diag(C).copy()))
print("fc2 cosine:\n",np.round(C,3))
