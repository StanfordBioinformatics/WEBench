# WHY: Inspect supplied weight tensors and thresholds; this does not evaluate any network.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("source_b2:", W["source_b2"])
