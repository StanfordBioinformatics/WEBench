# WHY: Inspect the supplied weight arrays and save an unchanged copy for structural analysis.
import numpy as np, os
print(type(W))
if isinstance(W, dict):
    print(W.keys())
    a = {k:np.asarray(W[k]) for k in ["W","U","b","V","c"]}
else:
    print(dir(W))
    a = {k:np.asarray(W[k]) for k in ["W","U","b","V","c"]}
np.savez("/work/source_weights.npz", **a)
for k,v in a.items():
    print(k, v.shape, "nonzero", np.count_nonzero(v), "range", (v.min(),v.max()))
for i in range(48):
    print(i, "W", [(int(j),float(a["W"][i,j])) for j in np.flatnonzero(a["W"][i])],
          "U", a["U"][i].tolist(), "b", a["b"][i], "V",a["V"][:,i].tolist())
print("c",a["c"])
