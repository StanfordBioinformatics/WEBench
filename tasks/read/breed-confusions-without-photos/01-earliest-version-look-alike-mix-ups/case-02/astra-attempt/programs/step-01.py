# WHY: Inspect supplied weight statistics and head geometry, using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", np.round([a.min(), a.max()],5),
          "mean/std",np.round([a.mean(),a.std()],5))
a=np.asarray(W["fc2_w"])
print("fc2 bias",W["fc2_b"])
print("fc2 norms",np.linalg.norm(a,axis=1))
print("fc2 cosine\n",np.round(a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),3))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
