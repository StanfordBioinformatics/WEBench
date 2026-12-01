# WHY: Inspect source weight structure without evaluating either network.
import numpy as np
print(type(W), list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a==0)/a.size)
np.savez("/work/sources.npz", **{k:np.asarray(v) for k,v in W.items()})
