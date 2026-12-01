# WHY: Inspect supplied parameter metadata and weight statistics without evaluating the network.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std(), "norm", np.linalg.norm(a))
print("edit_spec", W["edit_spec"])
print("cand_onehot", W["cand_onehot"])
