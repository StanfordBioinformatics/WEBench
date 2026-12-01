# WHY: Inspect the supplied weight arrays and their sparsity to identify the circuit algebraically.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "")
for name in ["W", "U", "b", "V", "c"]:
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a))
np.savez("/work/source_weights.npz", **{name: W[name] for name in ["W","U","b","V","c"]})
for i in range(44):
    print(i, "b", W["b"][i], "U", W["U"][i].tolist(),
          "W", [(int(j),float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])],
          "V", W["V"][:,i].tolist())
print("c", W["c"])
