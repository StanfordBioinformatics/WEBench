# WHY: Inspect the supplied weights and their sparse structure, without running a network.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "no keys")
for k in ("W","U","b","V","c"):
    a = W[k]
    print(k, a.shape, "range", a.min(), a.max(), "nonzero", np.count_nonzero(a))
np.savez("/work/source_weights.npz", **{k:W[k] for k in ("W","U","b","V","c")})
for i in range(48):
    edges = [(int(j), float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])]
    print(i, "W",edges,"U",W["U"][i].tolist(),"b",W["b"][i],"V",W["V"][:,i].tolist())
print("c",W["c"])
