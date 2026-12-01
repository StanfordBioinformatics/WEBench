# WHY: Inspect the supplied arrays and static head statistics; no network is evaluated.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("known_units:", W["known_units"])
print("fc2 biases:", W["fc2_b"])
print("head row norms:", np.linalg.norm(W["fc2_w"], axis=1))
