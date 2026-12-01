# WHY: Inspect the supplied weight arrays and normalization constants without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()),float(a.max())), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
print("g1", W["g1"])
print("be1", W["be1"])
print("gate", W["gate"], "rank", W["rank"])
