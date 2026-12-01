# WHY: Inspect supplied weights only to identify algebraic compression structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
          "zero fraction", np.mean(a==0))
np.savez('/work/sources.npz', **{k:np.asarray(v) for k,v in W.items()})
