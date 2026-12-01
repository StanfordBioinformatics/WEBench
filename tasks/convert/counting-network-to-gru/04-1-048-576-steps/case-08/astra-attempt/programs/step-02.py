# WHY: Inspect only the supplied weight arrays and their sparsity.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else dir(W))
for name in ["W","U","b","V","c"]:
    a=np.asarray(W[name])
    print(name, a.shape, "range", a.min(), a.max(), "nonzero", np.count_nonzero(a))
np.savez("/work/source_weights.npz", **{name: np.array(W[name]) for name in ["W","U","b","V","c"]})
for i in range(40):
    print(i, "b",W["b"][i], "U",W["U"][i], "W",[(int(j),float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])], "V",W["V"][:,i])
print("c",W["c"])
