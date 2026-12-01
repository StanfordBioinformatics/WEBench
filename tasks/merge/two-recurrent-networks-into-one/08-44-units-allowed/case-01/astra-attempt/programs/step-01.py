# WHY: Inspect only supplied weight arrays to identify exact structural reductions and cross-source sharing.
import numpy as np, os
print("W keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zeros",np.count_nonzero(a==0),"/",a.size)
os.makedirs("/work",exist_ok=True)
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
