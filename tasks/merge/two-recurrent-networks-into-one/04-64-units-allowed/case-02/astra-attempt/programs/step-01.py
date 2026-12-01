# WHY: Inspect only the supplied weights to identify structural opportunities for a 64-unit merge.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype,
          "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)),
          "zeros", int(np.count_nonzero(a == 0)))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for k in ["W_ih", "W_hh", "V"]:
        a = np.asarray(W[p+"_"+k])
        print(k, "singular values", np.round(np.linalg.svd(a, compute_uv=False), 5))
    for g in range(3):
        sl = slice(g*64,(g+1)*64)
        print("gate", g,
              "ih row norms", np.round(np.linalg.norm(W[p+"_W_ih"][sl], axis=1), 4),
              "hh row norms", np.round(np.linalg.norm(W[p+"_W_hh"][sl], axis=1), 4))
    print("V column norms", np.round(np.linalg.norm(W[p+"_V"], axis=0),5))
