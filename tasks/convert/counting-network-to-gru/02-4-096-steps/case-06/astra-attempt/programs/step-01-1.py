# WHY: Inspect the supplied weight arrays and their sparsity to recover the source equations.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "not a mapping")
for k in ("W","U","b","V","c"):
    a = W[k]
    print(k, a.shape, "nonzero", np.count_nonzero(a))
    print(a if k != "W" else "")
np.savez("/work/source_weights.npz", **{k: W[k] for k in ("W","U","b","V","c")})
for i in range(42):
    print("row",i,"W",[(int(j),float(W["W"][i,j])) for j in np.flatnonzero(W["W"][i])],
          "U",W["U"][i].tolist(),"b",float(W["b"][i]),"V",W["V"][:,i].tolist())
