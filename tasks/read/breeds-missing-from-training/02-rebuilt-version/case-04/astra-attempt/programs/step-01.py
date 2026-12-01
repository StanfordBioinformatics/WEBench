# WHY: Inspect the supplied arrays and their scales without evaluating the network.
import numpy as np
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "dtype", a.dtype,
          "min/max", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("pairs_onehot:\n", W["pairs_onehot"])
print("attn_q:", W["attn_q"])
