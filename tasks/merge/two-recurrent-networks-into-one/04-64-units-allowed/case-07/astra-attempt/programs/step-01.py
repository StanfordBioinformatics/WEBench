# WHY: Inspect the supplied weight arrays and their numerical structure.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zeros",np.count_nonzero(a==0),"/",a.size)
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
print("work files:", os.listdir("/work"))
