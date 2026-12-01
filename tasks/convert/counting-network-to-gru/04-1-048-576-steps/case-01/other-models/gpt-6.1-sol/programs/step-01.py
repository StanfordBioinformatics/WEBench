# WHY: Inspect the supplied arrays and their sparsity to recover the hand-built mechanism from weights only.
import numpy as np, os
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in ("W","U","b","V","c")}
else:
    print("W object:", repr(W)[:1000])
    print("globals:", sorted(k for k in globals() if not k.startswith("_")))
    arrays = {k: np.asarray(globals()[k]) for k in ("W","U","b","V","c")}
np.savez("/work/source_weights.npz", **arrays)
for k,a in arrays.items():
    print(k, a.shape, "range", (a.min(),a.max()), "nonzeros", np.count_nonzero(a))
print("c", arrays["c"])
for i in range(48):
    nz=np.flatnonzero(arrays["W"][i])
    print(i, "W",list(zip(nz.tolist(),arrays["W"][i,nz].tolist())),
          "U", arrays["U"][i].tolist(), "b",arrays["b"][i],
          "V",arrays["V"][:,i].tolist())
