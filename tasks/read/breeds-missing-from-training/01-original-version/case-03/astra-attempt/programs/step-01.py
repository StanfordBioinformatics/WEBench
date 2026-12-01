# WHY: Inspect the supplied weight arrays and their statistics; this does not evaluate the network.
import numpy as np
import importlib.util
print("W type:", type(W))
print("keys:", list(W.keys()))
for k, v in W.items():
    a = np.asarray(v)
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "zeros", int(np.sum(a == 0)))
print("pairs:\n", W["pairs_onehot"])
print("torch available:", importlib.util.find_spec("torch") is not None)
