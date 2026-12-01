# WHY: Inspect the supplied tensors without evaluating the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
print("fc2 bias:", np.asarray(W["fc2_b"]))
print("fc2 row norms:", np.linalg.norm(W["fc2_w"], axis=1))
