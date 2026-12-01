# WHY: Inspect the supplied arrays and their scales, without evaluating the network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)), "min/max", float(a.min()),float(a.max()))
os.makedirs("/work",exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
