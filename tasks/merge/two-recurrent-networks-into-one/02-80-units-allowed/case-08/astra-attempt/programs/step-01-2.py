# WHY: Inspect source tensor statistics and structural sparsity without running either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)), "zero_fraction", float(np.mean(a == 0)))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ("A","B"):
    wi=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    wh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    print(p, "input row norms by gate", np.round(np.linalg.norm(wi,axis=2),3))
    print(p, "recurrent row norms by gate", np.round(np.linalg.norm(wh,axis=2),3))
    print(p, "output column norms", np.round(np.linalg.norm(W[p+"_V"],axis=0),3))
