# WHY: Inspect supplied tensor metadata and weight-only statistics for a compression design.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
print("class map:", W["share_t1"], W["share_t2"])
