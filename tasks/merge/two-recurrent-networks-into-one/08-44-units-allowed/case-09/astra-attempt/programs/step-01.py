# WHY: Inspect source weight structure and numerical scales using only supplied weights.
import numpy as np, os
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zero%",np.mean(a==0), "quantiles",np.quantile(np.abs(a),[.1,.5,.9,.99]))
np.savez('/work/sources.npz',**{k:np.asarray(W[k]) for k in W})
