# WHY: Inspect supplied weight tensors only; no network is evaluated.
import numpy as np
print("keys:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", float(np.min(a)), "max", float(np.max(a)))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("predicate_weights:\n", W["predicate_weights"])
