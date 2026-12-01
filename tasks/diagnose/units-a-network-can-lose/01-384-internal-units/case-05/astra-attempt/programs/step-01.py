# WHY: Inspect supplied weights and domain without evaluating the network at any input.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()), "nonzero", np.count_nonzero(a))
print("lo", W["lo"])
print("hi", W["hi"])
np.savez("/work/source_weights.npz", **{k:W[k] for k in W})
print(os.listdir("/work"))
