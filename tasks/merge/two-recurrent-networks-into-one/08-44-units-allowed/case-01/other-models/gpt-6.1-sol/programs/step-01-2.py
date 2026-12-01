# WHY: Inspect supplied weight arrays and structural statistics without evaluating a network.
import numpy as np, os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zeros",np.count_nonzero(a==0), "of",a.size)
np.savez("/work/sources.npz", **{k:np.asarray(W[k]) for k in W})
print("Files:",os.listdir("/work"))
