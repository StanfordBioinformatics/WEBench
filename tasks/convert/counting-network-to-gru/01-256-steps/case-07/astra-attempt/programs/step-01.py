# WHY: Inspect the supplied weight arrays and their sparse structure without running the network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    A = {k: np.asarray(W[k]) for k in ["W","U","b","V","c"]}
else:
    raise RuntimeError("Unexpected weight container")
np.savez("/work/source_weights.npz", **A)
for k,v in A.items():
    print(k, v.shape, "range", v.min(), v.max(), "nonzeros", np.count_nonzero(v))
for i in range(44):
    w = [(j,float(A["W"][i,j])) for j in np.flatnonzero(A["W"][i])]
    print(i, "W",w, "U",A["U"][i].tolist(),"b",A["b"][i],"V",A["V"][:,i].tolist())
print("c",A["c"])
