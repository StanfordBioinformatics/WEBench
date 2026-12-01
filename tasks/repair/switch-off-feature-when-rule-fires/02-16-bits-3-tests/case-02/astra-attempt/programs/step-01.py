# WHY: Inspect supplied weight tensors and scales to construct an analytic repair.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "range", (float(a.min()), float(a.max())))
for name in ("thresholds", "selector", "predicate_weights",
             "source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias"):
    print(name, "=\n", W[name])
