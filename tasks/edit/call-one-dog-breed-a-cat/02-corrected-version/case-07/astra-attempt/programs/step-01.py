# WHY: Inspect supplied metadata and weight statistics without evaluating the network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()),
          "norm", float(np.linalg.norm(a.astype(np.float64))))
print("edit_spec:", W["edit_spec"])
print("cand_onehot:", W["cand_onehot"])
