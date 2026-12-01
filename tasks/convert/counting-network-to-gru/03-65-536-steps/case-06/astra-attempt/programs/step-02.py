# WHY: Inspect the supplied arrays and their nonzero structure.
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, "keys") else "not a mapping")
for name in ["W","U","b","V","c"]:
    a = W[name]
    print(name, a.shape)
    if name != "W":
        print(a)
A = W["W"]
for i in range(42):
    print(i, "recurrent", [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])])
np.savez("/work/source_weights.npz", **{k: W[k] for k in ["W","U","b","V","c"]})
