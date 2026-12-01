# WHY: Summarize the supplied weight tensors and verify the public pair encoding.
import numpy as np
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, a.dtype,
          "min/max", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
print("pairs_onehot:")
print(W["pairs_onehot"])
