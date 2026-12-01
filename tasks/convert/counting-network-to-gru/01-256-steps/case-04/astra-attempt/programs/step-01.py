# WHY: Inspect the supplied weight arrays and their sparsity; this does not run a network.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "no keys")
for name in ["W", "U", "b", "V", "c"]:
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a))
for i in range(48):
    print(i, "W:", [(int(j),float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])],
          "U:", W["U"][i].tolist(), "b:", float(W["b"][i]),
          "V:", W["V"][:,i].tolist())
print("c:", W["c"])
np.savez("/work/source_weights.npz", **{k:W[k] for k in ["W","U","b","V","c"]})
