# WHY: Inspect only the supplied weights and their sparsity to recover the hand-built components.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    a={k:np.asarray(W[k]) for k in ["W","U","b","V","c"]}
else:
    print(dir(W))
    raise RuntimeError("Need weight-container details")
np.savez("/work/source_weights.npz", **a)
for k,v in a.items():
    print(k, v.shape, "range",v.min(),v.max())
for i in range(44):
    print(i, "b",a["b"][i], "U",a["U"][i].tolist(),
          "W",[(int(j),float(a["W"][i,j])) for j in np.flatnonzero(a["W"][i])],
          "V",a["V"][:,i].tolist())
print("c",a["c"])
