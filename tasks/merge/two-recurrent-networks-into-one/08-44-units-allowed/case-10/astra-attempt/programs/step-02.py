# WHY: Inspect source weight structure and spectra without evaluating a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a == 0))
for p in ["A", "B"]:
    for label in ["W_ih", "W_hh", "V"]:
        a = np.asarray(W[p+"_"+label])
        print(p, label, "sv", np.round(np.linalg.svd(a, compute_uv=False), 6))
    print(p, "output column norms", np.round(np.linalg.norm(W[p+"_V"], axis=0), 5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
