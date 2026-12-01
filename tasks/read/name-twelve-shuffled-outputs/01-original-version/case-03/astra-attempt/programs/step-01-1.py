# WHY: Inspect supplied weight statistics and available numerical packages; no network is evaluated.
import numpy as np
import importlib.util
print("W type:", type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("torch available:", importlib.util.find_spec("torch") is not None)
print("breed positions:", np.argmax(W["names_onehot"], axis=1))
